"""SMR V1 strategy — rule-based context extraction + injection."""

from __future__ import annotations

import re


def build_smr_context(story: str, question: str, lang: str = "en") -> str:
    """Extract ToM context from story and format as reference block."""
    is_zh = lang == "zh"
    characters = _extract_characters(story, is_zh)
    perspective_events = _extract_perspective_events(story, characters, is_zh)
    state_changes = _extract_state_changes(story, is_zh)
    knowledge_states = _build_knowledge_states(characters, perspective_events, state_changes, is_zh)

    if not knowledge_states:
        return ""

    if is_zh:
        lines = ["[参考：故事分析]"]
        lines.extend(f"- {ks}" for ks in knowledge_states)
        lines.append("注意：以上分析仅供参考，请根据故事内容作答。")
    else:
        lines = ["[Reference: Story Analysis]"]
        lines.extend(f"- {ks}" for ks in knowledge_states)
        lines.append("Note: Answer based on the story, not this reference.")

    return "\n".join(lines)


_SKIP_WORDS = {
    "The", "A", "An", "In", "At", "On", "After", "Before", "When", "While", "Then", "Now",
    "They", "He", "She", "It", "We", "You", "But", "And", "Or", "So", "If", "Where", "What",
    "Who", "How", "This", "That", "These", "Those", "His", "Her", "Its", "Their", "Our",
    "Does", "Can", "Will", "Did", "Has", "Had", "Let", "May", "Not", "Just", "Only", "Still",
    "Also", "Very", "Been", "Being", "Here", "Some", "Every", "Each", "Both", "Any", "Most",
    "More", "Than", "Too", "Even", "Much", "Well", "Because", "Since", "Until", "During",
    "Without", "However", "Although", "Through", "Between", "Against", "Across", "Along",
    "Around", "Behind", "Below", "Beside", "Beyond", "Inside", "Outside", "Under", "Above",
    "Story", "Question", "Candidate", "Answers", "Answer", "Option", "Note", "Based",
    "Box", "Bag", "Room", "Hall", "Garden", "Kitchen", "Park", "School", "Home", "Book",
    "Ball", "Doll", "Hat", "Car", "Door", "Window", "Table", "Chair", "Basket", "Sponge",
    "Banana", "Apple", "Monkey", "Cat", "Dog", "Handbag", "Backpack", "Briefcase",
    "Bedroom", "Parking", "Cabbage", "Sticker", "Rainbow", "Pattern", "Flower",
    "Kite", "Airplane", "Robot", "Planet", "City", "Laboratory", "Satellite",
    "Competition", "Meeting", "Office", "Restaurant", "Store", "Shop",
}


def _extract_characters(story: str, is_zh: bool) -> list[str]:
    chars: set[str] = set()
    if is_zh:
        for m in re.finditer(r"[小大老][刚明丽红华英强伟军芳](?= |,|，|。|在|说|把|从|到|离|看|发|和|与)", story):
            chars.add(m.group()[:2])
    for m in re.finditer(r"\b([A-Z][a-z]{1,14})\b", story):
        if m.group(1) not in _SKIP_WORDS:
            chars.add(m.group(1))
    return list(chars)[:6]


def _extract_perspective_events(story: str, characters: list[str], is_zh: bool) -> list[str]:
    events: list[str] = []
    lower = story.lower()
    for char in characters:
        lc = char.lower()
        if is_zh:
            if f"{char}离开" in story or f"{char}走出" in story:
                events.append(f"{char}离开了现场（离开后发生的事{char}不知道）")
            if f"{char}不在" in story or f"{char}没看到" in story:
                events.append(f"{char}不在场，无法直接观察后续事件")
        else:
            leave_pats = [f"{lc} leaves", f"{lc} left", f"{lc} went away", f"{lc} walks out",
                          f"{lc} goes to", f"{lc} stepped out", f"{lc} was called away", f"{lc} went to"]
            if any(p in lower for p in leave_pats):
                events.append(f"{char} left the scene — events after departure are unknown to {char}")
            absent_pats = [f"{lc} is not there", f"{lc} was not", f"{lc} didn't see",
                           f"without {lc}", f"{lc} is absent", f"{lc} was away"]
            if any(p in lower for p in absent_pats):
                events.append(f"{char} was absent and cannot have direct knowledge of those events")
    return events


def _extract_state_changes(story: str, is_zh: bool) -> list[str]:
    changes: list[str] = []
    if is_zh:
        for pat in [
            r"([^\s，。]{2,4})把([^\s，。]{1,6})移动到了([^\s，。]{1,6})",
            r"([^\s，。]{2,4})将([^\s，。]{1,6})放(?:到了?|进了?)([^\s，。]{1,6})",
            r"([^\s，。]{2,4})把([^\s，。]{1,6})藏(?:到了?|进了?)([^\s，。]{1,6})",
        ]:
            for m in re.finditer(pat, story):
                changes.append(f"{m.group(1)}把{m.group(2)}移到了{m.group(3)}")
    else:
        en_pats = [
            r"(\w+)\s+moves?\s+(?:the\s+)?(\w[\w\s]{0,20}?)\s+(?:to|into)\s+(?:the\s+)?(\w[\w\s]{0,20}?)(?=[.,!?\s]|$)",
            r"(\w+)\s+puts?\s+(?:the\s+)?(\w[\w\s]{0,20}?)\s+(?:in|into|inside)\s+(?:the\s+)?(\w[\w\s]{0,20}?)(?=[.,!?\s]|$)",
            r"(\w+)\s+hides?\s+(?:the\s+)?(\w[\w\s]{0,20}?)\s+(?:in|inside|behind)\s+(?:the\s+)?(\w[\w\s]{0,20}?)(?=[.,!?\s]|$)",
            r"(\w+)\s+places?\s+(?:the\s+)?(\w[\w\s]{0,20}?)\s+(?:on|in|into)\s+(?:the\s+)?(\w[\w\s]{0,20}?)(?=[.,!?\s]|$)",
            r"(\w+)\s+transfers?\s+(?:the\s+)?(\w[\w\s]{0,20}?)\s+(?:to|into)\s+(?:the\s+)?(\w[\w\s]{0,20}?)(?=[.,!?\s]|$)",
        ]
        for pat in en_pats:
            for m in re.finditer(pat, story, re.I):
                changes.append(f"{m.group(1)} moves {m.group(2).strip()} to {m.group(3).strip()}")
    return changes


def _build_knowledge_states(
    characters: list[str],
    perspective_events: list[str],
    state_changes: list[str],
    is_zh: bool,
) -> list[str]:
    if not state_changes and not perspective_events:
        return []

    states: list[str] = []
    absents: list[str] = []
    for e in perspective_events:
        if is_zh:
            if "离开" in e:
                absents.append(e[:2])
        else:
            if "left" in e or "absent" in e:
                absents.append(e.split(" ")[0])

    for change in state_changes:
        for absent in absents:
            if is_zh:
                m = re.search(r"把(.+?)移到了(.+)", change)
                if m:
                    states.append(f"{absent}不在场，不知道{m.group(1)}已被移动 → {absent}不了解{m.group(1)}的当前位置")
            else:
                obj_m = re.search(r"(?:moves?|puts?|hides?|places?|transfers?)\s+(.+?)\s+(?:to|in|into|out|on|from)", change, re.I)
                obj = obj_m.group(1) if obj_m else "the item"
                states.append(f'{absent} was absent when this happened: "{change}" → {absent} does NOT know the current state of {obj}')

    present = [c for c in characters if c not in absents]
    if state_changes and present:
        for change in state_changes:
            if is_zh:
                states.append(f"{'、'.join(present)}知道最新状态：{change}")
            else:
                states.append(f"{', '.join(present)} know the current state: {change}")

    return states
