import os

import pytest

from llm_coding_agent import CodingTools


@pytest.fixture
def project(tmp_path):
    (tmp_path / "hello.txt").write_text("one\ntwo\nthree\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.txt").write_text("nested content\n")
    return tmp_path


@pytest.fixture
def tools(project):
    return CodingTools(project)


class TestPathConfinement:
    def test_relative_path_resolves_against_root(self, tools):
        assert "one" in tools.read_file("hello.txt")

    def test_absolute_path_inside_root_allowed(self, tools, project):
        assert "one" in tools.read_file(str(project / "hello.txt"))

    def test_dotdot_escape_rejected(self, tools):
        result = tools.read_file("../outside.txt")
        assert result.startswith("Error:")
        assert "outside" in result.lower()

    def test_absolute_path_outside_root_rejected(self, tools):
        result = tools.read_file("/etc/hostname")
        assert result.startswith("Error:")

    def test_symlink_escape_rejected(self, tools, project, tmp_path_factory):
        secret_dir = tmp_path_factory.mktemp("secret")
        (secret_dir / "secret.txt").write_text("secret\n")
        os.symlink(secret_dir / "secret.txt", project / "link.txt")
        result = tools.read_file("link.txt")
        assert result.startswith("Error:")


class TestReadFile:
    def test_returns_line_numbers(self, tools):
        result = tools.read_file("hello.txt")
        lines = result.splitlines()
        assert lines[0] == "     1\tone"
        assert lines[1] == "     2\ttwo"
        assert lines[2] == "     3\tthree"

    def test_reads_nested_file(self, tools):
        assert "nested content" in tools.read_file("sub/nested.txt")

    def test_missing_file(self, tools):
        result = tools.read_file("nope.txt")
        assert result.startswith("Error:")
        assert "not found" in result.lower()

    def test_directory(self, tools):
        result = tools.read_file("sub")
        assert result.startswith("Error:")
        assert "directory" in result.lower()

    def test_offset_and_limit(self, tools, project):
        (project / "many.txt").write_text(
            "".join(f"line {i}\n" for i in range(1, 101))
        )
        result = tools.read_file("many.txt", offset=10, limit=2)
        lines = result.splitlines()
        assert lines[0] == "    11\tline 11"
        assert lines[1] == "    12\tline 12"
        assert len([l for l in lines if "\t" in l]) == 2

    def test_offset_beyond_end(self, tools):
        result = tools.read_file("hello.txt", offset=100)
        assert result.startswith("Error:")

    def test_long_lines_truncated(self, tools, project):
        (project / "long.txt").write_text("x" * 5000 + "\n")
        result = tools.read_file("long.txt")
        assert "x" * 2000 in result
        assert "x" * 2001 not in result
        assert "truncated" in result

    def test_output_size_capped_with_paging_hint(self, tools, project):
        # 2000 lines of 100 chars each is way over the 50KB output cap
        (project / "big.txt").write_text(("y" * 100 + "\n") * 2000)
        result = tools.read_file("big.txt")
        assert len(result) < 60_000
        assert "offset" in result

    def test_binary_file(self, tools, project):
        (project / "blob.bin").write_bytes(bytes(range(256)) * 4)
        result = tools.read_file("blob.bin")
        assert result.startswith("Error:")
        assert "binary" in result.lower()
        assert "1024" in result  # size in bytes

    def test_empty_file(self, tools, project):
        (project / "empty.txt").write_text("")
        result = tools.read_file("empty.txt")
        assert "empty" in result.lower()


class TestToolbox:
    def test_is_llm_toolbox(self):
        import llm

        assert issubclass(CodingTools, llm.Toolbox)

    def test_exposes_read_file_tool(self, tools):
        # llm prefixes Toolbox method tools with the class name
        names = [tool.name for tool in tools.tools()]
        assert "CodingTools_read_file" in names


class TestWriteFile:
    def test_creates_file(self, tools, project):
        result = tools.write_file("new.txt", "hello\n")
        assert (project / "new.txt").read_text() == "hello\n"
        assert "6 bytes" in result

    def test_creates_parent_directories(self, tools, project):
        tools.write_file("a/b/c.txt", "deep\n")
        assert (project / "a" / "b" / "c.txt").read_text() == "deep\n"

    def test_overwrites_existing(self, tools, project):
        tools.write_file("hello.txt", "replaced\n")
        assert (project / "hello.txt").read_text() == "replaced\n"

    def test_rejects_escape(self, tools):
        result = tools.write_file("../evil.txt", "x")
        assert result.startswith("Error:")

    def test_rejects_directory_target(self, tools):
        result = tools.write_file("sub", "x")
        assert result.startswith("Error:")


class TestEditFile:
    def test_simple_replacement(self, tools, project):
        result = tools.edit_file("hello.txt", "two", "TWO")
        assert (project / "hello.txt").read_text() == "one\nTWO\nthree\n"
        assert not result.startswith("Error:")

    def test_returns_diff_of_change(self, tools):
        result = tools.edit_file("hello.txt", "two", "TWO")
        assert "-two" in result
        assert "+TWO" in result

    def test_old_string_not_found(self, tools, project):
        result = tools.edit_file("hello.txt", "missing", "x")
        assert result.startswith("Error:")
        assert "not found" in result.lower()
        assert (project / "hello.txt").read_text() == "one\ntwo\nthree\n"

    def test_ambiguous_old_string(self, tools, project):
        (project / "dupe.txt").write_text("same\nsame\n")
        result = tools.edit_file("dupe.txt", "same", "diff")
        assert result.startswith("Error:")
        assert "2 times" in result
        assert "replace_all" in result
        assert (project / "dupe.txt").read_text() == "same\nsame\n"

    def test_replace_all(self, tools, project):
        (project / "dupe.txt").write_text("same\nsame\n")
        result = tools.edit_file("dupe.txt", "same", "diff", replace_all=True)
        assert (project / "dupe.txt").read_text() == "diff\ndiff\n"
        assert "2 replacements" in result

    def test_old_equals_new(self, tools):
        result = tools.edit_file("hello.txt", "two", "two")
        assert result.startswith("Error:")

    def test_missing_file(self, tools):
        result = tools.edit_file("nope.txt", "a", "b")
        assert result.startswith("Error:")

    def test_multiline_replacement(self, tools, project):
        result = tools.edit_file("hello.txt", "one\ntwo", "1\n2")
        assert (project / "hello.txt").read_text() == "1\n2\nthree\n"

    def test_rejects_escape(self, tools):
        result = tools.edit_file("/etc/hosts", "localhost", "x")
        assert result.startswith("Error:")
