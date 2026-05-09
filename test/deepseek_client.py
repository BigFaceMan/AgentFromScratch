'''
Author: ssp
Date: 2026-05-08 16:17:41
LastEditTime: 2026-05-08 21:54:46
'''
import os
import json
from openai import OpenAI
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk


def call_async():
    client = OpenAI( api_key=os.environ.get('DEEPSEEK_API_KEY'), base_url="https://api.deepseek.com")

    response = client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "你好?"},
        ],
        stream=True,
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}}
    )

    index = 0
    for chunk in response:

        if not chunk.choices:
            continue

        print("===================================")
        print("Chunk index:", index)
        print(f"Chunk content: {chunk}")
        print()
        print("===================================")

        index = index + 1

        delta = chunk.choices[0].delta
        reasoning_content = getattr(delta, "reasoning_content", None)
        content = getattr(delta, "content", None)

        if reasoning_content:
            print(reasoning_content, end="", flush=True)
        if content:
            print(content, end="", flush=True)

def call_sync():
    client = OpenAI(
    api_key=os.environ.get('DEEPSEEK_API_KEY'),
    base_url="https://api.deepseek.com")

    response = client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "你好"},
        ],
        stream=False,
        reasoning_effort="high",
        extra_body={"thinking": {"type": "enabled"}}
    )

    print(response.choices[0].message.content)


if __name__ == "__main__":
    # call_sync()
    call_async()