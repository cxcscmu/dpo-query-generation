from typing import Any

from langchain_openai import ChatOpenAI


def init_llm(api_key: str, base_url: str, config: dict[str, Any]) -> ChatOpenAI:
    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        **config,
    )
