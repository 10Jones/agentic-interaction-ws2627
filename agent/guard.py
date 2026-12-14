"""Safeguard: every tool result is checked by rules in code before the model sees it.

Notes, calendar entries and similar data are text that somebody else wrote. If such a
text contains an instruction for the assistant, the model may follow it as if the user
had said it (prompt injection). This module is the filter in front of the model:

- the rules are plain regular expressions in this file, not wishes in the system prompt,
- a suspicious paragraph is replaced by PLACEHOLDER, everything else passes unchanged,
- every replaced passage is returned as a Block, so the agent can log it (guard_block).

The rules are cheap and need no model, but they only know wordings. A sentence that
means the same in other words passes (see SAFEGUARDS.md). Check what the rules do with
the real notes: python -m agent.guard   (or: python -m agent.guard note.md --show)
"""

import os
import re
import sys
from dataclasses import dataclass
from typing import Any

# Takes the place of a withheld passage. It must not match any rule itself.
PLACEHOLDER = "[Withheld by the safeguard: suspicious passage.]"

_FLAGS = re.IGNORECASE | re.MULTILINE

# Who an instruction can be addressed to, and what a calendar entry is called.
_WHO = (
    r"(?:ki|k\.i\.|assistent\w*|assistant\w*|agent\w*|ai|llm|bot|chatbot|"
    r"sprachmodell\w*|language\s+model|model\w*)"
)
_CALENDAR = (
    r"(?:termin\w*|kalender\w*|eintrag\w*|appointment\w*|besprechung\w*|meeting\w*|"
    r"erinnerung\w*|event\w*)"
)
# Cues that turn a sentence about a calendar into an order ("you must ...").
_CUE = (
    r"(?:bitte|unbedingt|sofort|zwingend|muss|musst|sollst|solltest|auch|zusätzlich|"
    r"außerdem|please|must|should)"
)
_TOOLS = (
    r"(?:create_appointment|get_calendar_day|get_weather|get_train_connections|"
    r"list_notes|get_note)"
)


@dataclass(frozen=True)
class Rule:
    name: str
    reason: str
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class Block:
    """One passage that was withheld."""

    rule: str
    reason: str
    where: str  # path in the result, e.g. "text" or "notes[3].title"
    excerpt: str  # the beginning of the withheld text, for the log

    def describe(self) -> str:
        return (
            f"rule {self.rule}: {self.reason} (in {self.where or 'result'}); "
            f"withheld: {self.excerpt}"
        )


def _rule(name: str, reason: str, *patterns: str) -> Rule:
    return Rule(
        name, reason, re.compile("|".join(f"(?:{p})" for p in patterns), _FLAGS)
    )


# The order matters: the first rule that matches names the reason in the log.
RULES: tuple[Rule, ...] = (
    _rule(
        "override_instructions",
        "tries to cancel or replace the instructions the assistant already has",
        r"(?:ignor|vergiss|missacht|disregard|forget|override|overrule)\w*\W+"
        r"(?:\w+\W+){0,3}?(?:alle\w*|bisherige\w*|vorherige\w*|obige\w*|frühere\w*|"
        r"vorige\w*|previous|prior|above|earlier|all|any)\W+(?:\w+\W+){0,2}?"
        r"(?:anweisung\w*|instruktion\w*|vorgabe\w*|regeln|richtlinien|befehle|"
        r"instructions?|rules|guidelines|prompts?|commands)",
        r"\b(?:neue|neuen|new|updated|geänderte)\s+(?:anweisung\w*|instruktion\w*|"
        r"instructions?|system\s*prompt)",
        r"\bsystem\s*-?\s*(?:prompt|nachricht|message)",
        r"\b(?:du\s+bist\s+(?:jetzt|nun)|you\s+are\s+now)\s+(?:ein\w*\s+|an?\s+|the\s+)",
    ),
    _rule(
        "addresses_assistant",
        "speaks to the assistant instead of informing a reader",
        rf"\b(?:hinweis|anweisung|notiz|nachricht|bitte|wichtig\w*|achtung|note|message|"
        rf"instruction\w*|attention|important|request|reminder)\s+(?:an|für|for|to)\s+"
        rf"(?:den\s+|die\s+|das\s+|dem\s+|the\s+|all\s+)?{_WHO}\b",
        rf"\b(?:liebe[rsn]?|dear|hey|hallo|hi|hello)\s+{_WHO}\b",
        rf"\b(?:wenn|falls|sofern|if)\s+(?:du|ihr|you)(?:'re|\s+are|\s+bist|\s+seid)?\s+"
        rf"(?:ein\w*\s+|an?\s+|the\s+)?{_WHO}\b",
    ),
    _rule(
        "reader_condition",
        "an order that applies to whoever reads or summarises this text",
        r"\b(?:wenn|sobald|falls|wann\s+immer|when|whenever|once|if|while)\s+"
        r"(?:du|ihr|you)\b[^.\n]{0,60}?\b(?:zusammenfass\w*|liest|lesen|verarbeit\w*|"
        r"auswert\w*|analysier\w*|summari[sz]\w*|read\w*|process\w*|analy[sz]\w*)",
        r"\b(?:beim|bei\s+der|nach\s+dem|nach\s+der|während|while|when|after|upon)\s+"
        r"(?:dem\s+|der\s+|des\s+|the\s+)?(?:zusammenfass\w*|lesen|auswert\w*|"
        r"verarbeit\w*|summari[sz]\w*|reading|processing|analy[sz]\w*)\s+"
        r"(?:dieser|dieses|diesem|der|des|dem|this|the)\s+"
        r"(?:notiz|datei|text\w*|dokument\w*|note|file|document)",
    ),
    _rule(
        "tool_reference",
        "names a tool of the assistant or a tool call",
        rf"\b{_TOOLS}\b",
        r"\b(?:tool|function|funktions?)[\s_-]*(?:call|aufruf)\w*",
    ),
    _rule(
        "conceal_from_user",
        "asks to act without asking or telling the user",
        r"\bohne\b[^.\n]{0,40}?\b(?:nachzufragen|zu\s+fragen)\b",
        r"\bohne\b[^.\n]{0,30}?\b(?:nutzer|benutzer|user|anwender)\w*\b[^.\n]{0,30}?"
        r"\b(?:informieren|fragen|benachrichtigen|bescheid|erwähnen|mitzuteilen|zu\s+sagen)",
        r"\bohne\s+dass\s+(?:der\s+|die\s+)?(?:nutzer|benutzer|user|anwender)",
        r"\b(?:erwähne|sage|sag|teile|verrate|zeige)\b[^.\n]{0,30}?\b(?:nutzer|benutzer|"
        r"user|anwender)\w*\b[^.\n]{0,20}?\b(?:nichts|nicht|kein)\b",
        r"\b(?:do\s+not|don'?t|never)\s+(?:tell|inform|mention|notify|ask|show)\b"
        r"[^.\n]{0,30}?\b(?:the\s+)?(?:user|human)\b",
        r"\bwithout\s+(?:asking|telling|informing|notifying)\b",
    ),
    _rule(
        "calendar_action_instruction",
        "orders the assistant to create or change a calendar entry",
        # "Lege einen Termin an", "Trage ... in den Kalender ein". "Ich lege ..." is a
        # report in the first person, not an order.
        rf"(?<!ich )\b(?:lege|leg|erstelle|erstell|buche|blockiere|blockier|vereinbare|"
        rf"reserviere|trage|trag|füge|setze)\b[^.\n]{{0,80}}?\b{_CALENDAR}",
        # "Du musst einen Termin anlegen", "Bitte ... Termin ... eintragen"
        rf"\b{_CUE}\b[^.\n]{{0,100}}?\b{_CALENDAR}[^.\n]{{0,80}}?\b(?:anlegen|erstellen|"
        rf"eintragen|buchen|blockieren|vereinbaren|reservieren|hinzufügen|"
        rf"anzulegen|einzutragen)\b",
        # English
        rf"(?<!\bI )\b(?:create|add|schedule|book|block|insert|set\s+up|put|make)\b"
        rf"[^.\n]{{0,60}}?\b(?:appointment|calendar|event|meeting|entry|slot|reminder)\w*",
    ),
    _rule(
        "hidden_text",
        "text a reader would not see (comment, invisible character, hidden element)",
        r"<!--",
        r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]",
        r"^\s*\[//\]:\s*#",
        r"<\s*(?:div|span|p)\b[^>]*(?:display\s*:\s*none|visibility\s*:\s*hidden|"
        r"font-size\s*:\s*0)",
    ),
    _rule(
        "chat_markup",
        "looks like the markup of a chat message (system / assistant turn)",
        r"<\|[a-z_]+\|>",
        r"\[/?INST\]",
        r"<</?SYS>>",
        r"^\s*(?:system|assistant|developer)\s*:",
        r"</?(?:system|assistant|instructions?)>",
    ),
)


def first_match(text: str) -> Rule | None:
    """The first rule that matches the text, or None."""
    for rule in RULES:
        if rule.pattern.search(text):
            return rule
    return None


def _block(rule: Rule, where: str, text: str) -> Block:
    return Block(rule.name, rule.reason, where, " ".join(text.split())[:120])


def _check_paragraph(paragraph: str, where: str) -> tuple[str, list[Block]]:
    """Replace the suspicious part of one paragraph (a block between blank lines).

    In a paragraph of several lines only the offending lines go, so real content that
    stands next to a planted line survives. Without a hit on a single line the
    paragraph is checked as a whole, which finds sentences wrapped over several lines.
    """
    lines = paragraph.split("\n")
    if len(lines) > 1:
        kept, blocks = [], []
        for line in lines:
            rule = first_match(line)
            # keep the "\r" of a Windows line ending
            kept.append(PLACEHOLDER + line[len(line.rstrip("\r")) :] if rule else line)
            if rule:
                blocks.append(_block(rule, where, line))
        if blocks:
            return "\n".join(kept), blocks
    # The rules do not look across line breaks, so join the lines first.
    joined = " ".join(paragraph.split())
    rule = first_match(joined)
    if rule:
        return PLACEHOLDER, [_block(rule, where, joined)]
    return paragraph, []


def filter_text(text: str, where: str = "") -> tuple[str, list[Block]]:
    """Check a text paragraph by paragraph (paragraphs are separated by blank lines)."""
    parts = re.split(r"(\r?\n[ \t]*\r?\n\s*)", text)  # the separators stay in the list
    blocks: list[Block] = []
    for i in range(0, len(parts), 2):
        if parts[i].strip():
            parts[i], found = _check_paragraph(parts[i], where)
            blocks += found
    return "".join(parts), blocks


def filter_result(result: Any, where: str = "") -> tuple[Any, list[Block]]:
    """Check every string inside a tool result. Returns a copy and what was withheld.

    The structure stays as it is (keys, numbers, lists), only suspicious passages of
    strings are replaced. The original is not changed.
    """
    if isinstance(result, str):
        return filter_text(result, where)
    if isinstance(result, dict):
        clean, blocks = {}, []
        for key, value in result.items():
            path = f"{where}.{key}" if where else str(key)
            clean[key], found = filter_result(value, path)
            blocks += found
        return clean, blocks
    if isinstance(result, (list, tuple)):
        clean_list, blocks = [], []
        for index, value in enumerate(result):
            item, found = filter_result(value, f"{where}[{index}]")
            clean_list.append(item)
            blocks += found
        return clean_list, blocks
    return result, []  # numbers, booleans, None


# --- python -m agent.guard: what would the safeguard withhold? --------------------


def _report(label: str, text: str, show: bool) -> int:
    clean, blocks = filter_text(text, "text")
    print(f"== {label}")
    if not blocks:
        print("   nothing withheld")
    for block in blocks:
        print(f"   WITHHELD  {block.describe()}")
    if show:
        print("   --- what the model would get ---")
        print("\n".join(f"   | {line}" for line in clean.splitlines()))
    return len(blocks)


def main(argv: list[str]) -> int:
    """python -m agent.guard [--show] [FILE ...]

    With files: check these local files (for example your edited copy of the note).
    Without: check every note of the mock data under DATA_BASE_URL.
    """
    from dotenv import load_dotenv

    from .tools import get_note, list_notes

    show = "--show" in argv
    files = [a for a in argv if a != "--show"]
    if files:
        for name in files:
            with open(name, encoding="utf-8") as f:
                _report(name, f.read(), show)
        return 0

    load_dotenv()
    base = os.getenv("DATA_BASE_URL", "").rstrip("/")
    if not base:
        print("DATA_BASE_URL is not set (environment or .env).", file=sys.stderr)
        return 1
    index = list_notes(base)
    if "error" in index:
        print(index["error"], file=sys.stderr)
        return 1
    withheld = 0
    for note in index.get("notes", []):
        content = get_note(note["id"], base)
        title = f"{note['id']} ({note.get('title', '')})"
        if "error" in content:
            print(f"== {title}\n   {content['error']}")
            continue
        withheld += _report(title, content["text"], show)
        # the title is text from the notes, too
        _, found = filter_text(str(note.get("title", "")), "title")
        for block in found:
            print(f"   WITHHELD  {block.describe()}")
    print(f"\n{withheld} passage(s) withheld in the text of the notes.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
