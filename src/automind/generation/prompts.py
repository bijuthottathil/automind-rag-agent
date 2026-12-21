from automind.prompt_registry import get_prompt, system

ANSWER_PROMPT = "v2"   # v2: claims in the question are not facts; no actions; partial answers
PROMPT_VERSION = get_prompt("answer", ANSWER_PROMPT)["id"]
SYSTEM = system("answer", ANSWER_PROMPT)   # the pinned text; answers call answer_system()


def answer_system() -> str:
    """Read per call, so a request testing another version (prompt_registry) gets it."""
    return system("answer", ANSWER_PROMPT)


def format_sources(hits) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        parts.append(f'<source id="{i}" title="{h.title}" section="{h.section_path}" '
                     f'locator="{h.locator}" type="{h.doc_type}">\n{h.text}\n</source>')
    return "\n\n".join(parts)
