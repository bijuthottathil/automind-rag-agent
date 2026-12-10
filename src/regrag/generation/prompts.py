from regrag.prompt_registry import get_prompt, system

PROMPT_VERSION = get_prompt("answer")["id"]
SYSTEM = system("answer")


def format_sources(hits) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        same = h.page_start == h.page_end
        pages = f"p. {h.page_start}" if same else f"pp. {h.page_start}-{h.page_end}"
        parts.append(f'<source id="{i}" doc="{h.source}" section="{h.section_path}" {pages}>\n'
                     f"{h.text}\n</source>")
    return "\n\n".join(parts)
