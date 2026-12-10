"""Download the public corpus listed in data/sources.yaml into data/raw/."""
import re
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).parents[1]


def main() -> None:
    out = ROOT / "data" / "raw"
    out.mkdir(parents=True, exist_ok=True)
    for item in yaml.safe_load((ROOT / "data" / "sources.yaml").read_text()):
        url = item.get("url")
        if not url or url == "TODO":
            print(f"skip (no url): {item['source']}")
            continue
        name = re.sub(r"[^A-Za-z0-9]+", "_", item["source"]).strip("_") + ".pdf"
        dest = out / name
        if dest.exists():
            continue
        try:
            r = httpx.get(url, follow_redirects=True, timeout=120,
                          headers={"User-Agent": "Mozilla/5.0 (regrag corpus downloader)"})
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF (bot protection page?)")
        except Exception as e:  # noqa: BLE001
            hint = " (download it manually from a browser)" if item.get("manual") else ""
            print(f"FAILED {item['source']}: {e}{hint}")
            continue
        dest.write_bytes(r.content)
        print(f"saved {dest.name}")


if __name__ == "__main__":
    main()
