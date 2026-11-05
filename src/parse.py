"""Parse generated replies, not the full input prompt or conversation.

Accept a single explicit answer with optional simple formatting. Ambiguous
replies, explanations, and free-text abstentions remain invalid so that parsing
does not silently change the measured answer or abstention rates.
"""

import re


INVALID = "invalid"

_ANSWER_PREFIX = re.compile(
    r"^(?:the\s+)?(?:final\s+)?answer(?:\s+is|\s*:)\s*",
    re.IGNORECASE,
)


def _clean_output(output: object) -> str:
    if not isinstance(output, str):
        return ""

    text = _ANSWER_PREFIX.sub("", output.strip(), count=1).strip()
    text = text.removesuffix(".").strip()

    # Allow one balanced wrapper around the answer, such as (B) or **YES**.
    for opening, closing in (("(", ")"), ("[", "]"), ("**", "**")):
        if text.startswith(opening) and text.endswith(closing):
            text = text[len(opening) : -len(closing)].strip()
            break

    return text


def parse_answer(output: object) -> str:
    """Return uppercase A-E, or 'invalid' when no single explicit choice exists.

    'I cannot tell' is invalid: abstention must be explicitly expressed as E.
    """
    answer = _clean_output(output).upper()
    return answer if answer in ("A", "B", "C", "D", "E") else INVALID


def parse_checker(output: object) -> str:
    """Return lowercase 'yes', 'no', or 'invalid'; never guess from free text."""
    answer = _clean_output(output).lower()
    return answer if answer in ("yes", "no") else INVALID
