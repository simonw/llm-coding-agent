import platform

import pytest

from llm_coding_agent import CodingAgent


@pytest.fixture
def project(tmp_path):
    (tmp_path / "hello.txt").write_text("one\ntwo\nthree\n")
    return tmp_path


def make_agent(fake_model_factory, project, script, **kwargs):
    model = fake_model_factory(script)
    agent = CodingAgent(model=model, root=project, **kwargs)
    return agent, model


class TestAgentLoop:
    def test_runs_tool_loop_to_completion(self, fake_model_factory, project):
        agent, model = make_agent(
            fake_model_factory,
            project,
            [
                [("CodingTools_read_file", {"path": "hello.txt"})],
                "The file has three lines",
            ],
        )
        result = agent.run("What is in hello.txt?")
        assert result.text == "The file has three lines"
        # The tool result was fed back to the model
        assert "two" in model.prompts[1].tool_results[0].output

    def test_records_tool_calls_and_results(self, fake_model_factory, project):
        agent, model = make_agent(
            fake_model_factory,
            project,
            [
                [("CodingTools_read_file", {"path": "hello.txt"})],
                "done",
            ],
        )
        result = agent.run("read it")
        assert len(result.tool_calls) == 1
        tool_call, tool_result = result.tool_calls[0]
        assert tool_call.name == "CodingTools_read_file"
        assert "one" in tool_result.output

    def test_multi_turn_conversation(self, fake_model_factory, project):
        agent, model = make_agent(
            fake_model_factory, project, ["first answer", "second answer"]
        )
        assert agent.run("one").text == "first answer"
        assert agent.run("two").text == "second answer"
        # Second prompt sees the first exchange as conversation history
        assert len(model.conversations[1].responses) >= 1

    def test_chain_limit_stops_runaway_loop(self, fake_model_factory, project):
        # A model that never stops calling tools
        script = [[("CodingTools_read_file", {"path": "hello.txt"})]] * 50
        agent, model = make_agent(
            fake_model_factory, project, script, approve=True, chain_limit=3
        )
        result = agent.run("loop forever")
        assert result.hit_limit
        assert len(result.tool_calls) <= 3


class TestChainLimitRecovery:
    READ = [("CodingTools_read_file", {"path": "hello.txt"})]

    def test_hit_limit_reports_pending_tool_calls(
        self, fake_model_factory, project
    ):
        agent, model = make_agent(
            fake_model_factory,
            project,
            [list(self.READ)] * 5,
            approve=True,
            chain_limit=2,
        )
        result = agent.run("loop")
        assert result.hit_limit
        assert result.pending_tool_calls
        assert result.pending_tool_calls[0].name == "CodingTools_read_file"

    def test_no_hit_limit_when_chain_completes_on_final_round(
        self, fake_model_factory, project
    ):
        # The model finishes with plain text on exactly the limit round -
        # that is a natural completion, not a limit stop
        agent, model = make_agent(
            fake_model_factory,
            project,
            [list(self.READ), "done"],
            approve=True,
            chain_limit=2,
        )
        result = agent.run("read it")
        assert result.text == "done"
        assert not result.hit_limit
        assert not result.pending_tool_calls

    def test_resume_after_hit_limit_continues_chain(
        self, fake_model_factory, project
    ):
        agent, model = make_agent(
            fake_model_factory,
            project,
            [list(self.READ), list(self.READ), "finished"],
            approve=True,
            chain_limit=2,
        )
        first = agent.run("go")
        assert first.hit_limit
        result = agent.resume()
        assert result.text == "finished"
        assert not result.hit_limit
        # The pending read executed exactly once and its result reached
        # the model on the resumed turn
        assert len(result.tool_calls) == 1
        assert "two" in model.prompts[-1].tool_results[0].output

    def test_resume_history_includes_prompts_and_tool_results(
        self, fake_model_factory, project
    ):
        # The resumed request must carry the full history - user turns
        # and results for already-executed calls - not just assistant
        # output; real APIs reject any tool call left without a result
        from llm.parts import TextPart, ToolResultPart

        agent, model = make_agent(
            fake_model_factory,
            project,
            [list(self.READ), list(self.READ), "finished"],
            approve=True,
            chain_limit=2,
        )
        agent.run("go")
        agent.resume()
        messages = model.prompts[-1].messages
        result_ids = {
            part.tool_call_id
            for message in messages
            for part in message.parts
            if isinstance(part, ToolResultPart)
        }
        assert result_ids == {"call_1", "call_2"}
        user_texts = [
            part.text
            for message in messages
            if message.role == "user"
            for part in message.parts
            if isinstance(part, TextPart)
        ]
        assert "go" in user_texts

    def test_resume_after_hit_limit_respects_approval_policy(
        self, fake_model_factory, project
    ):
        # A mutating call left pending by the limit was never approved,
        # so resuming must send it through the approval policy again -
        # here the default policy, which pauses
        agent, model = make_agent(
            fake_model_factory,
            project,
            [
                list(self.READ),
                [
                    (
                        "CodingTools_write_file",
                        {"path": "new.txt", "content": "made it\n"},
                    )
                ],
                "wrote it",
            ],
            chain_limit=2,
        )
        first = agent.run("go")
        assert first.hit_limit
        paused = agent.resume()
        assert paused.paused
        assert not (project / "new.txt").exists()
        result = agent.resume()
        assert result.text == "wrote it"
        assert (project / "new.txt").read_text() == "made it\n"

    def test_run_after_hit_limit_cancels_pending_calls(
        self, fake_model_factory, project
    ):
        # A fresh prompt instead of resume() must not leave dangling
        # tool calls in the history (real APIs reject that) - the
        # pending calls get cancelled results attached to the new turn
        agent, model = make_agent(
            fake_model_factory,
            project,
            [list(self.READ), list(self.READ), "stopped"],
            approve=True,
            chain_limit=2,
        )
        first = agent.run("go")
        assert first.hit_limit
        result = agent.run("stop that")
        assert result.text == "stopped"
        [tool_result] = model.prompts[-1].tool_results
        assert tool_result.output.startswith("Cancelled")


class TestSystemPrompt:
    def test_default_system_prompt_sent_on_first_turn(
        self, fake_model_factory, project
    ):
        agent, model = make_agent(fake_model_factory, project, ["hi"])
        agent.run("hello")
        system = model.prompts[0].system
        assert str(project) in system
        assert platform.system() in system
        assert "read_file" in system

    def test_extra_system_text_appended(self, fake_model_factory, project):
        agent, model = make_agent(
            fake_model_factory, project, ["hi"], system="Always speak French."
        )
        agent.run("hello")
        system = model.prompts[0].system
        assert "Always speak French." in system
        assert str(project) in system


class TestPermissions:
    WRITE_SCRIPT = [
        [("CodingTools_write_file", {"path": "new.txt", "content": "made it\n"})],
        "I wrote the file",
    ]

    def test_approve_true_runs_mutating_tools(self, fake_model_factory, project):
        agent, model = make_agent(
            fake_model_factory, project, list(self.WRITE_SCRIPT), approve=True
        )
        result = agent.run("write it")
        assert result.text == "I wrote the file"
        assert (project / "new.txt").read_text() == "made it\n"

    def test_approve_callable_denial_cancels_tool(self, fake_model_factory, project):
        agent, model = make_agent(
            fake_model_factory,
            project,
            list(self.WRITE_SCRIPT),
            approve=lambda tool, tool_call: False,
        )
        result = agent.run("write it")
        assert not (project / "new.txt").exists()
        # The model was told about the cancellation and kept going
        assert "Cancelled" in model.prompts[1].tool_results[0].output
        assert result.text == "I wrote the file"

    def test_approve_callable_receives_tool_and_call(
        self, fake_model_factory, project
    ):
        seen = []

        def approve(tool, tool_call):
            seen.append((tool, tool_call))
            return True

        agent, model = make_agent(
            fake_model_factory, project, list(self.WRITE_SCRIPT), approve=approve
        )
        agent.run("write it")
        assert seen[0][1].name == "CodingTools_write_file"
        assert seen[0][1].arguments["path"] == "new.txt"

    def test_read_only_tools_never_ask(self, fake_model_factory, project):
        def approve(tool, tool_call):
            raise AssertionError("approve should not be called for reads")

        agent, model = make_agent(
            fake_model_factory,
            project,
            [
                [("CodingTools_read_file", {"path": "hello.txt"})],
                "done",
            ],
            approve=approve,
        )
        assert agent.run("read").text == "done"

    def test_default_policy_pauses_on_mutating_tool(
        self, fake_model_factory, project
    ):
        agent, model = make_agent(
            fake_model_factory, project, list(self.WRITE_SCRIPT)
        )
        result = agent.run("write it")
        assert result.paused
        assert not (project / "new.txt").exists()
        assert result.pending_tool_calls[0].name == "CodingTools_write_file"

    def test_resume_after_pause_executes_pending_call(
        self, fake_model_factory, project
    ):
        agent, model = make_agent(
            fake_model_factory, project, list(self.WRITE_SCRIPT)
        )
        paused = agent.run("write it")
        assert paused.paused
        result = agent.resume()
        assert result.text == "I wrote the file"
        assert (project / "new.txt").read_text() == "made it\n"
        assert not result.paused

    def test_resume_without_pause_is_an_error(self, fake_model_factory, project):
        agent, model = make_agent(fake_model_factory, project, ["hi"])
        agent.run("hello")
        with pytest.raises(ValueError):
            agent.resume()


class TestLogging:
    def test_run_logs_to_db_when_given(self, fake_model_factory, project, tmp_path):
        import sqlite_utils

        db = sqlite_utils.Database(tmp_path / "logs.db")
        agent, model = make_agent(
            fake_model_factory,
            project,
            [
                [("CodingTools_read_file", {"path": "hello.txt"})],
                "done",
            ],
            db=db,
        )
        agent.run("read it")
        rows = list(db["responses"].rows)
        assert len(rows) == 2
        assert len(set(row["conversation_id"] for row in rows)) == 1

    def test_no_db_means_no_logging(self, fake_model_factory, project):
        agent, model = make_agent(fake_model_factory, project, ["hi"])
        assert agent.db is None
        agent.run("hello")


class TestExistingConversation:
    def test_agent_continues_supplied_conversation(
        self, fake_model_factory, project
    ):
        model = fake_model_factory(["first", "second"])
        conversation = model.conversation()
        conversation.prompt("warm up").text()

        agent = CodingAgent(model=model, root=project, conversation=conversation)
        result = agent.run("continue please")
        # The pre-existing exchange means no system prompt is re-sent
        assert not model.prompts[-1].system
        assert agent.conversation is conversation
