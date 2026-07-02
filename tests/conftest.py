import llm
import pytest
from llm.models import Model, ToolCall


class FakeModel(Model):
    """A scripted tool-calling model for tests.

    Each step in the script is either a string (yielded as model text) or
    a list of (tool_name, arguments) tuples emitted as tool calls. One
    step is consumed per model invocation.
    """

    can_stream = True
    supports_tools = True

    def __init__(self, script, model_id="fake"):
        self.model_id = model_id
        self.script = list(script)
        self.prompts = []
        self.conversations = []

    def execute(self, prompt, stream, response, conversation):
        self.prompts.append(prompt)
        self.conversations.append(conversation)
        if not self.script:
            yield "(script exhausted)"
            return
        step = self.script.pop(0)
        if isinstance(step, str):
            yield step
        else:
            for name, arguments in step:
                response.add_tool_call(ToolCall(name=name, arguments=arguments))
            yield ""


@pytest.fixture
def fake_model_factory():
    return FakeModel
