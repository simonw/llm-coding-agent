import llm
import pytest
from click.testing import CliRunner
from llm.plugins import pm


@pytest.fixture
def project(tmp_path, monkeypatch):
    # Keep llm's own state (logs db, keys) out of the user's home directory
    monkeypatch.setenv("LLM_USER_PATH", str(tmp_path / "llm-user-dir"))
    (tmp_path / "hello.txt").write_text("one\ntwo\nthree\n")
    return tmp_path


@pytest.fixture
def fake_model(fake_model_factory):
    """Register a scripted fake model with llm for the duration of a test."""
    holder = {}

    class FakeModelPlugin:
        __name__ = "FakeModelPlugin"

        @llm.hookimpl
        def register_models(self, register):
            register(holder["model"])

    plugin = FakeModelPlugin()

    def register(script):
        holder["model"] = fake_model_factory(script, model_id="fake")
        if not pm.has_plugin("fake-model-plugin"):
            pm.register(plugin, name="fake-model-plugin")
        return holder["model"]

    yield register
    try:
        pm.unregister(name="fake-model-plugin")
    except Exception:
        pass


def invoke(args, input=""):
    from llm.cli import cli

    return CliRunner().invoke(cli, args, input=input, catch_exceptions=False)


class TestPluginRegistration:
    def test_llm_code_command_registered(self, project):
        result = invoke(["code", "--help"])
        assert result.exit_code == 0
        assert "coding agent" in result.output.lower()

    def test_coding_tools_registered_as_llm_tools(self):
        assert "CodingTools" in llm.get_tools()


class TestCodeCommand:
    def test_initial_prompt_prints_response(self, project, fake_model):
        fake_model(["hi from the fake model"])
        result = invoke(["code", "say hi", "-m", "fake", "-d", str(project)])
        assert result.exit_code == 0
        assert "hi from the fake model" in result.output

    def test_interactive_prompts_from_stdin(self, project, fake_model):
        fake_model(["first reply", "second reply"])
        result = invoke(
            ["code", "-m", "fake", "-d", str(project)],
            input="question one\nquestion two\n",
        )
        assert "first reply" in result.output
        assert "second reply" in result.output

    def test_quit_command_exits(self, project, fake_model):
        fake_model(["should not appear"])
        result = invoke(
            ["code", "-m", "fake", "-d", str(project)],
            input="!quit\nignored\n",
        )
        assert result.exit_code == 0
        assert "should not appear" not in result.output

    def test_tool_calls_are_rendered(self, project, fake_model):
        fake_model(
            [
                [("CodingTools_read_file", {"path": "hello.txt"})],
                "it has three lines",
            ]
        )
        result = invoke(["code", "read hello.txt", "-m", "fake", "-d", str(project)])
        assert "read_file" in result.output
        assert "it has three lines" in result.output

    def test_system_option_appends_to_system_prompt(self, project, fake_model):
        model = fake_model(["ok"])
        invoke(
            ["code", "hi", "-m", "fake", "-d", str(project), "-s", "Be terse."]
        )
        assert "Be terse." in model.prompts[0].system
        assert str(project) in model.prompts[0].system

    def test_chain_limit_notice(self, project, fake_model):
        fake_model([[("CodingTools_read_file", {"path": "hello.txt"})]] * 10)
        result = invoke(
            [
                "code",
                "loop",
                "-m",
                "fake",
                "-d",
                str(project),
                "--yolo",
                "--chain-limit",
                "2",
            ]
        )
        assert "chain limit" in result.output.lower()

    def test_continue_after_chain_limit_resumes(self, project, fake_model):
        read = [("CodingTools_read_file", {"path": "hello.txt"})]
        model = fake_model([read, read, read, "all done"])
        result = invoke(
            [
                "code",
                "go",
                "-m",
                "fake",
                "-d",
                str(project),
                "--yolo",
                "--chain-limit",
                "2",
            ],
            input="continue\n",
        )
        assert result.exit_code == 0
        assert "all done" in result.output
        # 'continue' resumed the chain - the pending call executed and
        # the word was never sent to the model as a prompt
        assert all(
            (prompt.prompt or "") != "continue" for prompt in model.prompts
        )

    def test_new_prompt_after_chain_limit_redirects(self, project, fake_model):
        read = [("CodingTools_read_file", {"path": "hello.txt"})]
        model = fake_model([read, read, "redirected"])
        result = invoke(
            [
                "code",
                "go",
                "-m",
                "fake",
                "-d",
                str(project),
                "--yolo",
                "--chain-limit",
                "2",
            ],
            input="do something else instead\n",
        )
        assert result.exit_code == 0
        assert "redirected" in result.output
        # The pending call was cancelled rather than left dangling
        [tool_result] = model.prompts[-1].tool_results
        assert tool_result.output.startswith("Cancelled")


WRITE_SCRIPT = [
    [("CodingTools_write_file", {"path": "new.txt", "content": "made it\n"})],
    "wrote the file",
]


class TestApprovals:
    def test_write_approved_with_y(self, project, fake_model):
        fake_model(list(WRITE_SCRIPT))
        result = invoke(
            ["code", "write it", "-m", "fake", "-d", str(project)],
            input="y\n",
        )
        assert (project / "new.txt").read_text() == "made it\n"
        assert "wrote the file" in result.output

    def test_write_denied_with_n(self, project, fake_model):
        model = fake_model(list(WRITE_SCRIPT))
        result = invoke(
            ["code", "write it", "-m", "fake", "-d", str(project)],
            input="n\n",
        )
        assert not (project / "new.txt").exists()
        assert "Cancelled" in model.prompts[1].tool_results[0].output

    def test_write_preview_shown_before_approval(self, project, fake_model):
        fake_model(list(WRITE_SCRIPT))
        result = invoke(
            ["code", "write it", "-m", "fake", "-d", str(project)],
            input="y\n",
        )
        assert "new.txt" in result.output
        assert "made it" in result.output

    def test_a_approves_rest_of_session(self, project, fake_model):
        fake_model(
            [
                [("CodingTools_write_file", {"path": "a.txt", "content": "A"})],
                [("CodingTools_write_file", {"path": "b.txt", "content": "B"})],
                "both written",
            ]
        )
        result = invoke(
            ["code", "write both", "-m", "fake", "-d", str(project)],
            input="a\n",
        )
        assert (project / "a.txt").exists()
        assert (project / "b.txt").exists()

    def test_yolo_skips_prompts(self, project, fake_model):
        fake_model(list(WRITE_SCRIPT))
        result = invoke(
            ["code", "write it", "-m", "fake", "-d", str(project), "--yolo"],
            input="",
        )
        assert (project / "new.txt").exists()

    def test_read_only_tools_do_not_prompt(self, project, fake_model):
        fake_model(
            [
                [("CodingTools_read_file", {"path": "hello.txt"})],
                "read done",
            ]
        )
        result = invoke(
            ["code", "read", "-m", "fake", "-d", str(project)], input=""
        )
        assert "read done" in result.output

    def test_command_approval_prompt_shows_command(self, project, fake_model):
        fake_model(
            [
                [("CodingTools_execute_command", {"command": "echo safe"})],
                "ran it",
            ]
        )
        result = invoke(
            ["code", "run echo", "-m", "fake", "-d", str(project)],
            input="y\n",
        )
        assert "echo safe" in result.output
        assert "ran it" in result.output

    def test_allow_pattern_pre_approves_commands(self, project, fake_model):
        fake_model(
            [
                [("CodingTools_execute_command", {"command": "echo allowed"})],
                "ran without asking",
            ]
        )
        result = invoke(
            [
                "code",
                "run echo",
                "-m",
                "fake",
                "-d",
                str(project),
                "--allow",
                "echo*",
            ],
            input="",
        )
        assert "ran without asking" in result.output

    def test_approving_command_with_a_allows_same_prefix(
        self, project, fake_model
    ):
        fake_model(
            [
                [("CodingTools_execute_command", {"command": "echo one"})],
                [("CodingTools_execute_command", {"command": "echo two"})],
                [("CodingTools_execute_command", {"command": "rm -rf /tmp/x"})],
                "all done",
            ]
        )
        # 'a' for the first echo, then a plain y for the rm (different prefix)
        result = invoke(
            ["code", "run things", "-m", "fake", "-d", str(project)],
            input="a\ny\n",
        )
        assert "all done" in result.output


class TestDisabledTools:
    def test_no_tool_disables_a_tool(self, project, fake_model):
        model = fake_model(
            [
                [("CodingTools_execute_command", {"command": "echo hi"})],
                "finished",
            ]
        )
        result = invoke(
            [
                "code",
                "run",
                "-m",
                "fake",
                "-d",
                str(project),
                "--no-tool",
                "execute_command",
                "--yolo",
            ],
            input="",
        )
        # The tool was not available so llm reports an error result
        output = model.prompts[1].tool_results[0].output
        assert "no such tool" in output.lower() or "error" in output.lower()


class TestLoggingAndContinue:
    def test_session_is_logged_to_llm_db(self, project, fake_model):
        import sqlite_utils
        from llm.cli import logs_db_path

        fake_model(["logged reply"])
        invoke(["code", "hi", "-m", "fake", "-d", str(project)])
        db = sqlite_utils.Database(logs_db_path())
        rows = list(db["responses"].rows)
        assert len(rows) == 1
        assert rows[0]["model"] == "fake"

    def test_continue_resumes_most_recent_conversation(self, project, fake_model):
        import sqlite_utils
        from llm.cli import logs_db_path

        fake_model(["first session reply"])
        invoke(["code", "one", "-m", "fake", "-d", str(project)])

        fake_model(["second session reply"])
        result = invoke(["code", "two", "-c", "-d", str(project)])
        assert "second session reply" in result.output

        db = sqlite_utils.Database(logs_db_path())
        rows = list(db["responses"].rows)
        assert len(rows) == 2
        assert len(set(row["conversation_id"] for row in rows)) == 1

    def test_cid_resumes_specific_conversation(self, project, fake_model):
        import sqlite_utils
        from llm.cli import logs_db_path

        fake_model(["first"])
        invoke(["code", "one", "-m", "fake", "-d", str(project)])
        db = sqlite_utils.Database(logs_db_path())
        conversation_id = list(db["responses"].rows)[0]["conversation_id"]

        fake_model(["second"])
        result = invoke(
            ["code", "two", "--cid", conversation_id, "-d", str(project)]
        )
        assert "second" in result.output
        rows = list(db["responses"].rows)
        assert all(row["conversation_id"] == conversation_id for row in rows)

    def test_continued_session_does_not_resend_system_prompt(
        self, project, fake_model
    ):
        fake_model(["first"])
        invoke(["code", "one", "-m", "fake", "-d", str(project)])
        model = fake_model(["second"])
        invoke(["code", "two", "-c", "-d", str(project)])
        assert not model.prompts[-1].system
