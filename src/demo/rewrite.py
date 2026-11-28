"""Free-form questions for the demo: map what the user typed to one of the tile's real dataset questions.

The model was trained only on RSVQA's templated questions, so a free-form question is never sent to it.
Instead the LLM picks, from the tile's numbered list, the one question that asks the same thing, or 0 when
none does. Code checks the reply (a number on the list) and the app shows the chosen question before
answering, so a loose mapping is visible. A question typed exactly as on the list (ignoring case and
punctuation) is matched by code alone, which also works offline.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.rag.explain_agent import LLMClient

SYSTEM_PROMPT = """You match a user's question about an aerial image to a fixed list of questions.
Reply with the number of the one listed question that asks the same thing as the user's question.
If no listed question asks the same thing, reply 0. A question about a different object, place or
quantity is not the same thing. Reply with the number only."""


@dataclass
class Mapping:
    row: int | None     # the demo record row of the chosen question, None when nothing fits
    question: str | None
    how: str            # "exact", "llm", "none" (the LLM found no match), "unavailable" or "invalid"
    detail: str = ""


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()


def build_messages(text: str, questions: list[str]) -> list[dict[str, str]]:
    listed = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Listed questions:\n{listed}\n\nUser's question: {text}\n\nNumber:"}]


def parse_reply(reply: str, count: int) -> int | None:
    """The chosen 1-based index, 0 for no match, or None when the reply is not a number on the list."""
    match = re.fullmatch(r"\s*(\d+)\s*\.?\s*", reply)
    if not match:
        return None
    number = int(match.group(1))
    return number if 0 <= number <= count else None


def map_question(text: str, choices: list[dict[str, Any]], client: LLMClient | None, max_chars: int) -> Mapping:
    """``choices`` are the tile's questions as {"row", "question"} dicts (``Demo.questions``)."""
    text = text.strip()
    if not text:
        return Mapping(None, None, "invalid", "Type a question first.")
    if len(text) > max_chars:
        return Mapping(None, None, "invalid", f"Keep the question under {max_chars} characters.")
    exact = {normalize(c["question"]): c for c in choices}
    if normalize(text) in exact:
        chosen = exact[normalize(text)]
        return Mapping(chosen["row"], chosen["question"], "exact")
    if client is None:
        return Mapping(None, None, "unavailable", "Free-form questions need the LLM (an API key and a connection); "
                                                 "only questions typed exactly as listed work offline.")
    try:
        reply, _ = client.complete(build_messages(text, [c["question"] for c in choices]))
    except RuntimeError as error:
        return Mapping(None, None, "unavailable", f"The LLM could not be reached ({error}).")
    number = parse_reply(reply, len(choices))
    if number is None:
        return Mapping(None, None, "invalid", "The LLM's reply was not a number on the list, so nothing was chosen.")
    if number == 0:
        return Mapping(None, None, "none", "None of this tile's questions asks that. Pick one from the list.")
    chosen = choices[number - 1]
    return Mapping(chosen["row"], chosen["question"], "llm")
