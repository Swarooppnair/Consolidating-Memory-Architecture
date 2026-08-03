from backend import ollama_client
from backend.memory import store

SYSTEM_TEMPLATE = """You are a helpful assistant with memory of past conversations.

{context_block}

Use this context when relevant to the user's current message, but don't force it into your response if it's not applicable."""


def _format_context(episodes: list[dict]) -> str:
    if not episodes:
        return "No relevant past context found."

    lines = ["Relevant context from memory:"]
    for ep in episodes:
        ts = ep["timestamp"][:19]
        lines.append(f"- [{ts}] {ep['role']}: {ep['content']}")
    return "\n".join(lines)


async def handle_chat(user_message: str) -> str:
    await store.add_episode("user", user_message)

    relevant = await store.search(user_message)
    context_block = _format_context(relevant)
    system_prompt = SYSTEM_TEMPLATE.format(context_block=context_block)

    response = await ollama_client.generate(user_message, system=system_prompt)

    await store.add_episode("assistant", response)
    return response
