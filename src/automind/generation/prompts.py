from automind.prompt_registry import get_prompt, system

PROMPT_VERSION = get_prompt("answer")["id"]
SYSTEM = system("answer")


def format_sources(hits) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        parts.append(f'<source id="{i}" title="{h.title}" section="{h.section_path}" '
                     f'locator="{h.locator}" type="{h.doc_type}">\n{h.text}\n</source>')
    return "\n\n".join(parts)
