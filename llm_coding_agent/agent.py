import datetime
import pathlib
import platform
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple, Union

import llm

from .tools import CodingTools

READ_ONLY_TOOLS = {"read_file", "list_files", "search_files"}
DEFAULT_CHAIN_LIMIT = 25

SYSTEM_PROMPT_PATH = pathlib.Path(__file__).parent / "system_prompt.md"


def _method_name(tool, tool_call):
    name = tool.name if tool is not None else tool_call.name
    prefix = "CodingTools_"
    return name[len(prefix):] if name.startswith(prefix) else name


@dataclass
class AgentResult:
    """The outcome of one CodingAgent.run() (or .resume()) invocation."""

    text: str
    tool_calls: List[Tuple[llm.ToolCall, llm.ToolResult]] = field(
        default_factory=list
    )
    paused: bool = False
    pending_tool_calls: List[llm.ToolCall] = field(default_factory=list)
    hit_limit: bool = False


class CodingAgent:
    """A coding agent loop around an LLM model and the CodingTools toolbox.

    approve controls what happens when the model wants to run a mutating
    tool (write_file, edit_file, execute_command - reads never ask):

    - None (default): the run pauses; call resume() once the pending
      calls have been approved out-of-band
    - True: every tool call is approved
    - a callable (tool, tool_call) -> bool: called per mutating tool
      call; returning False cancels that call and the model is told

    on_text and on_tool are optional streaming callbacks: on_text(chunk)
    fires for each chunk of model output, on_tool(tool_call, tool_result)
    after each executed tool call.
    """

    def __init__(
        self,
        model: Union[str, llm.models.Model, None] = None,
        root: Union[str, pathlib.Path] = ".",
        approve: Union[None, bool, Callable] = None,
        chain_limit: int = DEFAULT_CHAIN_LIMIT,
        system: Optional[str] = None,
        key: Optional[str] = None,
        options: Optional[dict] = None,
        disabled_tools: Optional[List[str]] = None,
        on_text: Optional[Callable] = None,
        on_tool: Optional[Callable] = None,
        conversation=None,
        db=None,
    ):
        if conversation is not None and model is None:
            model = conversation.model
        if model is None or isinstance(model, str):
            model = llm.get_model(model)
        self.model = model
        # llm serializes toolbox constructor arguments to the logs
        # database as JSON, so pass root as a plain string
        self.tools = CodingTools(str(root))
        self.root = self.tools.root
        self.approve = approve
        self.chain_limit = chain_limit
        self.extra_system = system
        self.key = key
        self.options = options
        self.disabled_tools = set(disabled_tools or ())
        self.on_text = on_text
        self.on_tool = on_tool
        self.db = db
        if db is not None:
            from llm.migrations import migrate

            migrate(db)
        if conversation is None:
            conversation = model.conversation()
        else:
            conversation.model = model
        self.conversation = conversation
        # A conversation with history already had its system prompt
        self._turns = len(conversation.responses)
        self._pending_tool_call_ids = None

    def set_model(self, model: Union[str, llm.models.Model]):
        """Switch models mid-session, keeping the conversation history."""
        if isinstance(model, str):
            model = llm.get_model(model)
        self.model = model
        self.conversation.model = model

    def _tools_list(self):
        if not self.disabled_tools:
            return [self.tools]
        return [
            tool
            for tool in self.tools.tools()
            if _method_name(tool, None) not in self.disabled_tools
        ]

    def system_prompt(self) -> str:
        prompt = SYSTEM_PROMPT_PATH.read_text().format(
            root=self.root,
            platform=platform.system(),
            date=datetime.date.today().isoformat(),
        )
        if self.extra_system:
            prompt += "\n" + self.extra_system
        return prompt

    def _before_call(self, tool, tool_call):
        if _method_name(tool, tool_call) in READ_ONLY_TOOLS:
            return
        if self.approve is True:
            return
        if callable(self.approve):
            if not self.approve(tool, tool_call):
                raise llm.CancelToolCall("User declined this tool call")
            return
        # Default policy: pause the chain until resume() is called
        pause = llm.PauseChain(
            "tool call {} requires approval".format(tool_call.name)
        )
        pause.tool_call = tool_call
        raise pause

    def _dangling_tool_calls(self):
        """Unresolved tool calls at the end of the conversation.

        Non-empty when a previous run stopped - chain limit, pause or
        interruption - after the model requested tool calls but before
        executing them. Tool results only enter the history on the next
        response's prompt, so a final response with tool calls always
        means those calls are unresolved.
        """
        if not self.conversation.responses:
            return []
        return self.conversation.responses[-1].tool_calls()

    def run(self, prompt: str) -> AgentResult:
        """Send a prompt and run the tool loop until the model finishes."""
        kwargs = {}
        if self._turns == 0:
            kwargs["system"] = self.system_prompt()
        dangling = self._dangling_tool_calls()
        if dangling:
            # A new prompt abandons calls left pending by a chain-limit
            # stop or an unresumed pause; APIs reject a history whose
            # tool calls have no results, so cancel them explicitly
            kwargs["tool_results"] = [
                llm.ToolResult(
                    name=tool_call.name,
                    output="Cancelled: this tool call was never executed",
                    tool_call_id=tool_call.tool_call_id,
                )
                for tool_call in dangling
            ]
            self._pending_tool_call_ids = None
        return self._run_chain(prompt=prompt, **kwargs)

    def resume(self) -> AgentResult:
        """Continue a run that paused for approval or hit the chain limit.

        After a pause the pending tool calls are treated as approved and
        executed; any new tool calls the model makes afterwards go
        through the normal approval policy again. After a chain-limit
        stop the pending calls were never offered for approval, so they
        go through the approval policy as they execute.
        """
        if not self._pending_tool_call_ids and not self._dangling_tool_calls():
            raise ValueError("Nothing to resume - the last run did not pause")
        # response.prompt.messages is the full chain that turn sent to
        # the model, so the last response's input plus its own output is
        # the complete history (response.messages() alone would drop
        # user turns and executed tool results)
        last_response = self.conversation.responses[-1]
        messages = list(last_response.prompt.messages)
        messages.extend(last_response.messages())
        return self._run_chain(messages=messages)

    def _run_chain(self, prompt=None, messages=None, **kwargs) -> AgentResult:
        approved_ids = self._pending_tool_call_ids or set()
        self._pending_tool_call_ids = None
        calls = []

        def before_call(tool, tool_call):
            if tool_call.tool_call_id in approved_ids:
                return
            self._before_call(tool, tool_call)

        def after_call(tool, tool_call, tool_result):
            calls.append((tool_call, tool_result))
            if self.on_tool:
                self.on_tool(tool_call, tool_result)

        chain = self.conversation.chain(
            prompt,
            messages=messages,
            tools=self._tools_list(),
            before_call=before_call,
            after_call=after_call,
            chain_limit=self.chain_limit,
            key=self.key,
            options=self.options,
            **kwargs
        )
        self._turns += 1
        texts = []
        paused = False
        hit_limit = False
        try:
            for response in chain.responses():
                if self.on_text:
                    for chunk in response:
                        if chunk:
                            self.on_text(chunk)
                text = response.text()
                if text:
                    texts.append(text)
        except llm.PauseChain:
            paused = True
        except ValueError as ex:
            if "Chain limit" not in str(ex):
                raise
            hit_limit = True
        if self.db is not None:
            chain.log_to_db(self.db)
        result = AgentResult(
            text="\n".join(texts),
            tool_calls=calls,
            paused=paused,
            hit_limit=hit_limit,
        )
        if paused or hit_limit:
            executed = {tool_call.tool_call_id for tool_call, _ in calls}
            last_response = self.conversation.responses[-1]
            result.pending_tool_calls = [
                tool_call
                for tool_call in last_response.tool_calls()
                if tool_call.tool_call_id not in executed
            ]
            if paused:
                self._pending_tool_call_ids = {
                    tool_call.tool_call_id
                    for tool_call in result.pending_tool_calls
                }
            elif not result.pending_tool_calls:
                # llm raises its chain-limit error even when the final
                # response finished with plain text - that is a natural
                # completion, not a limit stop
                result.hit_limit = False
        return result
