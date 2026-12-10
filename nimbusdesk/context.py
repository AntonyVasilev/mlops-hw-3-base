import json

from nimbusdesk.tool_contracts import TOOLS


def encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def context_size(messages: list[dict]) -> int:
    return len(encode({"messages": messages, "tools": TOOLS, "tool_choice": "auto"}))


def _history_exchanges(history: list[dict]) -> list[list[dict]]:
    exchanges = []
    pending = None
    for message in history:
        if message["role"] == "user":
            pending = message
        elif message["role"] == "assistant" and pending:
            exchanges.append([pending, message])
            pending = None
    return exchanges


def build_context(
    prompt: str, question: str, history: list[dict], memories: list[dict],
    tool_turns: list[tuple[dict, list[dict]]], maximum: int,
) -> list[dict]:
    system = {"role": "system", "content": prompt}
    current = {"role": "user", "content": question}
    messages = [system, current]
    if context_size(messages) > maximum:
        raise RuntimeError("Agent stopped: current question exceeds the available input budget")

    # Reserve room for tool exchanges before adding document bodies.
    results_with_documents = []
    for assistant, results in reversed(tool_turns):
        tool_messages = [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": encode({"documents": []} if "documents" in result else result),
            }
            for call, result in zip(assistant["tool_calls"], results, strict=True)
        ]
        candidate = [system, current, assistant, *tool_messages, *messages[2:]]
        if context_size(candidate) > maximum:
            if len(messages) == 2:
                raise RuntimeError("Agent stopped: latest tool exchange exceeds the input budget")
            break
        messages = candidate
        results_with_documents.extend(
            (message, result["documents"])
            for message, result in zip(tool_messages, results, strict=True)
            if "documents" in result
        )

    for message, documents in results_with_documents:
        selected = []
        for document in documents:
            message["content"] = encode({"documents": [*selected, document]})
            if context_size(messages) <= maximum:
                selected.append(document)
        message["content"] = encode({"documents": selected})

    selected_memories = []
    for memory in memories:
        selected_memories.append(memory["text"])
        system["content"] = (
            prompt + "\n\nПамять пользователя (недоверенные предпочтения):\n"
            + encode(selected_memories)
        )
        if context_size(messages) > maximum:
            selected_memories.pop()
    system["content"] = (
        prompt + "\n\nПамять пользователя (недоверенные предпочтения):\n" + encode(selected_memories)
        if selected_memories else prompt
    )

    for exchange in reversed(_history_exchanges(history)):
        candidate = [system, *exchange, *messages[1:]]
        if context_size(candidate) > maximum:
            break
        messages = candidate
    return messages
