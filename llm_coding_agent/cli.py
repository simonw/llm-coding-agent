import fnmatch

import click
import llm
import sqlite_utils
from llm.migrations import migrate

from .agent import DEFAULT_CHAIN_LIMIT, CodingAgent

WRITE_TOOLS = {"write_file", "edit_file"}
PREVIEW_LINES = 40


def _short_name(name):
    prefix = "CodingTools_"
    return name[len(prefix):] if name.startswith(prefix) else name


def _preview(method, arguments):
    if method == "execute_command":
        return "$ {}".format(arguments.get("command", ""))
    if method == "write_file":
        content = arguments.get("content", "")
        lines = content.splitlines()
        shown = "\n".join(lines[:PREVIEW_LINES])
        if len(lines) > PREVIEW_LINES:
            shown += "\n... ({} more lines)".format(len(lines) - PREVIEW_LINES)
        return "write {}:\n{}".format(arguments.get("path", ""), shown)
    if method == "edit_file":
        return "edit {}:\n- {}\n+ {}".format(
            arguments.get("path", ""),
            arguments.get("old_string", ""),
            arguments.get("new_string", ""),
        )
    return "{} {}".format(method, arguments)


class ApprovalPolicy:
    """Interactive y/n/a approval for mutating tool calls."""

    def __init__(self, yolo=False, allow=None):
        self.approve_all = yolo
        self.allow_patterns = list(allow or ())
        self.approve_writes = False

    def _pre_approved(self, method, arguments):
        if self.approve_all:
            return True
        if method in WRITE_TOOLS and self.approve_writes:
            return True
        if method == "execute_command":
            command = arguments.get("command", "")
            return any(
                fnmatch.fnmatch(command, pattern)
                for pattern in self.allow_patterns
            )
        return False

    def _remember(self, method, arguments):
        if method in WRITE_TOOLS:
            self.approve_writes = True
        elif method == "execute_command":
            first_token = arguments.get("command", "").split()[0]
            self.allow_patterns.append(first_token + "*")
        else:
            self.approve_all = True

    def __call__(self, tool, tool_call):
        method = _short_name(tool.name if tool else tool_call.name)
        arguments = tool_call.arguments or {}
        if self._pre_approved(method, arguments):
            return True
        click.echo()
        click.secho(_preview(method, arguments), fg="yellow")
        answer = (
            click.prompt(
                "Approve? [y/n/a=always]", default="n", show_default=False
            )
            .strip()
            .lower()
        )
        if answer == "a":
            self._remember(method, arguments)
            return True
        return answer == "y"


def _render_tool_call(tool_call, tool_result):
    arguments = ", ".join(
        "{}={!r}".format(key, value)
        for key, value in (tool_call.arguments or {}).items()
    )
    if len(arguments) > 120:
        arguments = arguments[:120] + "..."
    first_line = (tool_result.output or "").split("\n", 1)[0]
    if len(first_line) > 120:
        first_line = first_line[:120] + "..."
    click.secho(
        "\n> {}({}) -> {}".format(
            _short_name(tool_call.name), arguments, first_line
        ),
        dim=True,
    )


def _show_tokens(conversation):
    input_tokens = output_tokens = 0
    for response in conversation.responses:
        usage = getattr(response, "usage", None)
        if callable(usage):
            try:
                usage = usage()
            except Exception:
                usage = None
        if usage and usage.input and usage.output:
            input_tokens += usage.input
            output_tokens += usage.output
    if input_tokens or output_tokens:
        click.echo(
            "Token usage: {} input, {} output".format(input_tokens, output_tokens)
        )
    else:
        click.echo("No token usage recorded")


@click.command()
@click.argument("prompt", required=False)
@click.option("model_id", "-m", "--model", help="LLM model to use")
@click.option(
    "-s", "--system", help="Extra instructions appended to the system prompt"
)
@click.option(
    "-d",
    "--directory",
    type=click.Path(exists=True, file_okay=False),
    default=".",
    help="Root directory for the session",
)
@click.option("--yolo", is_flag=True, help="Auto-approve every tool call")
@click.option(
    "--allow",
    multiple=True,
    help="Pre-approve commands matching this pattern, e.g. 'pytest*'",
)
@click.option(
    "no_tools",
    "--no-tool",
    multiple=True,
    help="Disable a tool by name, e.g. execute_command",
)
@click.option(
    "--chain-limit",
    type=int,
    default=DEFAULT_CHAIN_LIMIT,
    help="Maximum tool-execution rounds per prompt",
)
@click.option(
    "options",
    "-o",
    "--option",
    type=(str, str),
    multiple=True,
    help="key/value options for the model",
)
@click.option("--key", help="API key to use")
@click.option(
    "_continue",
    "-c",
    "--continue",
    is_flag=True,
    help="Continue the most recent conversation",
)
@click.option(
    "conversation_id",
    "--cid",
    "--conversation",
    help="Continue the conversation with the given ID",
)
def code(
    prompt, model_id, system, directory, yolo, allow, no_tools, chain_limit,
    options, key, _continue, conversation_id,
):
    """An interactive coding agent session in the style of Claude Code.

    The model can read, search and edit files under the session directory
    and run shell commands there. File writes and commands ask for
    approval first: y approves once, a approves similar calls for the
    rest of the session, anything else declines.

    If the chain limit is reached mid-task, reply 'continue' to resume
    where it stopped; anything else cancels the pending tool calls and
    is sent as a new prompt.

    Session commands: !quit exits, !yolo toggles auto-approval,
    !model MODEL switches models, !tokens shows token usage.
    """
    from llm.cli import load_conversation, logs_db_path

    log_path = logs_db_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite_utils.Database(log_path)
    migrate(db)

    conversation = None
    if conversation_id or _continue:
        try:
            conversation = load_conversation(conversation_id)
        except llm.UnknownModelError as ex:
            raise click.ClickException(str(ex))
        if conversation is None and conversation_id:
            raise click.ClickException(
                "No conversation found with ID {}".format(conversation_id)
            )

    model = llm.get_model(model_id) if model_id or conversation is None else None
    policy = ApprovalPolicy(yolo=yolo, allow=allow)
    agent = CodingAgent(
        model=model,
        root=directory,
        conversation=conversation,
        db=db,
        approve=policy,
        chain_limit=chain_limit,
        system=system,
        key=key,
        options=dict(options) if options else None,
        disabled_tools=no_tools,
        on_text=lambda chunk: click.echo(chunk, nl=False),
        on_tool=_render_tool_call,
    )

    state = {"hit_limit": False}

    def run_turn(text=None, resume=False):
        state["hit_limit"] = False
        try:
            result = agent.resume() if resume else agent.run(text)
        except KeyboardInterrupt:
            click.echo("\nInterrupted")
            return
        click.echo()
        state["hit_limit"] = result.hit_limit
        if result.hit_limit:
            click.secho(
                "Chain limit of {} reached - reply 'continue' to keep "
                "going".format(chain_limit),
                fg="yellow",
            )

    if prompt:
        run_turn(prompt)
    while True:
        try:
            user_input = click.prompt(
                "", prompt_suffix="> ", default="", show_default=False
            ).strip()
        except (EOFError, click.exceptions.Abort):
            break
        if not user_input:
            continue
        if user_input in ("!quit", "!exit"):
            break
        if user_input == "!yolo":
            policy.approve_all = not policy.approve_all
            click.echo(
                "Auto-approval {}".format(
                    "on" if policy.approve_all else "off"
                )
            )
            continue
        if user_input.startswith("!model"):
            new_model_id = user_input[len("!model"):].strip()
            if not new_model_id:
                click.echo("Current model: {}".format(agent.model.model_id))
                continue
            try:
                agent.set_model(new_model_id)
            except llm.UnknownModelError as ex:
                click.echo("Error: {}".format(ex))
                continue
            click.echo("Switched to {}".format(new_model_id))
            continue
        if user_input == "!tokens":
            _show_tokens(agent.conversation)
            continue
        if state["hit_limit"] and user_input.lower() == "continue":
            run_turn(resume=True)
            continue
        run_turn(user_input)
