# llm-coding-agent

[![PyPI](https://img.shields.io/pypi/v/llm-coding-agent.svg)](https://pypi.org/project/llm-coding-agent/)
[![Tests](https://github.com/simonw/llm-coding-agent/actions/workflows/test.yml/badge.svg)](https://github.com/simonw/llm-coding-agent/actions/workflows/test.yml)
[![Changelog](https://img.shields.io/github/v/release/simonw/llm-coding-agent?include_prereleases&label=changelog)](https://github.com/simonw/llm-coding-agent/releases)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/simonw/llm-coding-agent/blob/main/LICENSE)

A coding agent built on LLM

## Installation

Install this library using `pip` (the `--pre` flag is needed while this depends on an LLM alpha release):
```bash
pip install --pre llm-coding-agent
```
## Usage

See [spec.md](spec.md) for the full design. So far the library provides the `CodingTools` toolbox, an [llm.Toolbox](https://llm.datasette.io/en/latest/python-api.html#python-api-toolbox) of coding tools confined to a root directory:

```python
from llm_coding_agent import CodingTools

tools = CodingTools("/path/to/project")
print(tools.read_file("README.md"))          # numbered lines, like cat -n
print(tools.read_file("big.log", offset=100, limit=50))
tools.write_file("notes/todo.md", "- ship it\n")   # creates parent dirs
print(tools.edit_file("app.py", "DEBUG = True", "DEBUG = False"))
```

`edit_file` performs exact string replacement: `old_string` must appear exactly once in the file (pass `replace_all=True` to replace every occurrence) and the tool returns a unified diff of the change so the model can verify what it did.

For exploring a project there are two search tools:

```python
print(tools.list_files("**/*.py"))            # newest first, respects .gitignore
print(tools.search_files("TODO", glob="*.py"))  # path:line:content matches
```

`search_files` uses [ripgrep](https://github.com/BurntSushi/ripgrep) when it is installed and falls back to a pure-Python scan (with identical output format) when it is not.

Shell commands run in the session root, with stdout and stderr interleaved and the exit code reported at the end:

```python
print(tools.execute_command("pytest -x", timeout=300))
```

On timeout (default 120s, capped at 600s) the entire process tree is killed and any partial output is returned.

All file access is confined to the root directory - relative paths resolve against it, and any path that escapes it (via `..`, absolute paths or symlinks) returns an `Error:` string instead of file content, so a model using these tools can see and correct its mistake.

## Development

To contribute to this library, first checkout the code. Then create a new virtual environment:
```bash
cd llm-coding-agent
python -m venv venv
source venv/bin/activate
```
Now install the dependencies and test dependencies:
```bash
python -m pip install -e '.[test]'
```
To run the tests:
```bash
python -m pytest
```
