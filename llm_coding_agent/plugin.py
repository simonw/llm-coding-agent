import llm

from .cli import code
from .tools import CodingTools


@llm.hookimpl
def register_commands(cli):
    cli.add_command(code, name="code")


@llm.hookimpl
def register_tools(register):
    register(CodingTools)
