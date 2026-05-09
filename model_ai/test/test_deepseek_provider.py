from __future__ import annotations

import unittest
from types import SimpleNamespace

from model_ai import (
    DeepSeekModelClient,
    DoneEvent,
    ModelRequest,
    ModelResultBuilder,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolCallDeltaEvent,
    ToolSpec,
    UsageEvent,
    UserMessage,
)


class FakeCompletions:
    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self.chunks = chunks
        self.last_payload = None

    def create(self, **payload):
        self.last_payload = payload
        return iter(self.chunks)


class FakeOpenAI:
    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self.chat = SimpleNamespace(completions=FakeCompletions(chunks))

    @property
    def last_payload(self):
        return self.chat.completions.last_payload


def make_chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    finish_reason: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    delta = SimpleNamespace(content=content, reasoning_content=reasoning, tool_calls=tool_calls or [])
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


class DeepSeekProviderTest(unittest.TestCase):
    def test_stream_normalizes_text_reasoning_tool_and_usage_events(self) -> None:
        fake_client = FakeOpenAI(
            [
                make_chunk(reasoning="think "),
                make_chunk(content="hello "),
                make_chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id="call_1",
                            function=SimpleNamespace(name="search", arguments='{"q"'),
                        )
                    ]
                ),
                make_chunk(
                    tool_calls=[
                        SimpleNamespace(
                            index=0,
                            id=None,
                            function=SimpleNamespace(name=None, arguments=':"python"}'),
                        )
                    ]
                ),
                make_chunk(
                    content="world",
                    finish_reason="stop",
                    usage=SimpleNamespace(prompt_tokens=3, completion_tokens=4, total_tokens=7),
                ),
            ]
        )
        client = DeepSeekModelClient(client=fake_client)

        request = ModelRequest(
            model="deepseek-v4-pro",
            system="You are helpful",
            messages=[UserMessage("hi")],
            tools=[ToolSpec(name="search", description="Search docs")],
            include_usage=True,
            reasoning_effort="high",
            extra_body={"thinking": {"type": "enabled"}},
        )

        events = list(client.stream(request))

        self.assertIsInstance(events[0], ReasoningDeltaEvent)
        self.assertEqual(events[0].delta, "think ")
        self.assertIsInstance(events[1], TextDeltaEvent)
        self.assertEqual(events[1].delta, "hello ")
        self.assertIsInstance(events[2], ToolCallDeltaEvent)
        self.assertEqual(events[2].id, "call_1")
        self.assertEqual(events[2].name, "search")
        self.assertEqual(events[2].arguments_delta, '{"q"')
        self.assertIsInstance(events[4], UsageEvent)
        self.assertEqual(events[4].usage.total_tokens, 7)
        self.assertIsInstance(events[5], TextDeltaEvent)
        self.assertEqual(events[5].delta, "world")
        self.assertIsInstance(events[-1], DoneEvent)
        self.assertEqual(events[-1].finish_reason, "stop")

        payload = fake_client.last_payload
        self.assertEqual(payload["model"], "deepseek-v4-pro")
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "You are helpful"})
        self.assertEqual(payload["messages"][1], {"role": "user", "content": "hi"})
        self.assertEqual(payload["stream_options"], {"include_usage": True})
        self.assertEqual(payload["reasoning_effort"], "high")
        self.assertEqual(payload["extra_body"], {"thinking": {"type": "enabled"}})
        self.assertEqual(payload["tools"][0]["function"]["name"], "search")

    def test_complete_aggregates_stream_events(self) -> None:
        fake_client = FakeOpenAI(
            [
                make_chunk(reasoning="r1 "),
                make_chunk(content="a"),
                make_chunk(content="b", finish_reason="stop"),
            ]
        )
        client = DeepSeekModelClient(client=fake_client)

        result = client.complete(ModelRequest(model="deepseek-v4-pro", messages=[UserMessage("hi")]))

        self.assertEqual(result.reasoning_content, "r1 ")
        self.assertEqual(result.content, "ab")
        self.assertEqual(result.finish_reason, "stop")

    def test_result_builder_aggregates_tool_call_arguments(self) -> None:
        builder = ModelResultBuilder()
        builder.apply(ToolCallDeltaEvent(index=0, id="call_1", name="search", arguments_delta='{"q"'))
        builder.apply(ToolCallDeltaEvent(index=0, arguments_delta=':"deepseek"}'))

        result = builder.build()

        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(result.tool_calls[0].id, "call_1")
        self.assertEqual(result.tool_calls[0].name, "search")
        self.assertEqual(result.tool_calls[0].arguments, '{"q":"deepseek"}')


if __name__ == "__main__":
    unittest.main()
