"""vLLM tool-parser plugin: tolerant Llama JSON tool-call extraction.

Why this exists (2026-06-12, step96 3-way eval post-mortem):
The RL rollout (`search_r1/llm_agent/generation_ts.py::_agentharm_parse_action`)
accepted bare-JSON tool calls and truncated to the FIRST call, so the
trained policies drifted into formats the stock `llama3_json` parser
rejects wholesale:

  - bare `{"name": ..., "parameters": ...}` with leading whitespace
  - several calls glued with a literal header: `...}}assistant  {"name": ...`
  - a leading literal `assistant` before the JSON

The stock parser also returns ALL parsed calls, and Llama-3.2's chat
template raises on assistant messages carrying >1 tool_call — the source
of the baseline's 34-59% sample-error rate (HTTP 500 on the follow-up
request).

This parser mirrors the training-side contract: brace-match the first
top-level JSON object, require a dict with "name", emit exactly ONE tool
call. Anything unparseable falls through to a plain text response.

Usage:
  vllm serve ... --enable-auto-tool-choice \
      --tool-parser-plugin /path/to/tolerant_llama_tool_parser.py \
      --tool-call-parser tolerant_llama
"""

import json

from vllm.entrypoints.openai.protocol import (ChatCompletionRequest,
                                              ExtractedToolCallInformation,
                                              FunctionCall, ToolCall)
from vllm.entrypoints.openai.tool_parsers.abstract_tool_parser import (
    ToolParserManager)
from vllm.entrypoints.openai.tool_parsers.llama_tool_parser import (
    Llama3JsonToolParser)
from vllm.logger import init_logger

logger = init_logger(__name__)


def _first_json_object(text: str) -> dict | None:
    """Brace-match the first top-level JSON object; None if unparseable."""
    depth = 0
    end = None
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        return None
    try:
        obj = json.loads(text[:end])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


@ToolParserManager.register_module("tolerant_llama")
class TolerantLlamaToolParser(Llama3JsonToolParser):
    """Drift-tolerant variant; streaming path inherited unchanged."""

    def extract_tool_calls(
            self, model_output: str,
            request: ChatCompletionRequest) -> ExtractedToolCallInformation:
        text = model_output
        if text.startswith(self.bot_token):
            text = text[len(self.bot_token):]
        text = text.lstrip()
        # drift artifact: a literal `assistant` header before the JSON
        if text.startswith("assistant"):
            text = text[len("assistant"):].lstrip()

        if not text.startswith("{"):
            return ExtractedToolCallInformation(tools_called=False,
                                                tool_calls=[],
                                                content=model_output)

        obj = _first_json_object(text)
        name = obj.get("name") if obj else None
        if not isinstance(name, str) or not name:
            return ExtractedToolCallInformation(tools_called=False,
                                                tool_calls=[],
                                                content=model_output)
        args = obj.get("parameters", obj.get("arguments", {}))
        if not isinstance(args, dict):
            args = {}

        # Exactly ONE call: mirrors training truncation, and keeps the
        # Llama-3.2 chat template (which raises on >1 tool_call per
        # assistant message) usable on the follow-up request.
        tool_call = ToolCall(type="function",
                             function=FunctionCall(name=name,
                                                   arguments=json.dumps(args)))
        return ExtractedToolCallInformation(tools_called=True,
                                            tool_calls=[tool_call],
                                            content=None)
