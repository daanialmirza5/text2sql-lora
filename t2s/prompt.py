"""The one prompt used for every model (base and fine-tuned), and SQL extraction."""
from __future__ import annotations

import re

SYSTEM = (
    "You translate questions into SQLite queries. Use only the tables and columns in the "
    "schema. Reply with a single SQL query and nothing else."
)

_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.I | re.S)
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_START_RE = re.compile(r"\b(SELECT|WITH)\b", re.I)


def messages(context: str, question: str, answer: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Schema:\n{context}\n\nQuestion: {question}"},
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def extract_sql(text: str) -> str:
    """Pull the query out of a model reply: drop think blocks and code fences, start at
    the first SELECT/WITH, stop at the first blank line or semicolon outside quotes."""
    text = _THINK_RE.sub("", text or "")
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1)
    start = _START_RE.search(text)
    if not start:
        return ""
    text = text[start.start():]
    text = re.split(r"\n\s*\n", text, maxsplit=1)[0]
    out, quote = [], None
    for ch in text:
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif ch == ";":
            break
        out.append(ch)
    return " ".join("".join(out).split())
