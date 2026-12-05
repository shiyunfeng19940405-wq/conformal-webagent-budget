"""Official replay indexing and explicit local evidence availability."""
import json
import os
from pathlib import Path
import re
from urllib.parse import urlparse
import runtime

NORMALIZE = {"textInput": "text_input", "paste": "text_input"}


def folders(raw, demo):
    raw = Path(raw)
    overlay = [Path(os.environ["WLX_EVIDENCE"]) / "demonstrations" / demo] if os.environ.get("WLX_EVIDENCE") else []
    return overlay + [raw / "replay" / demo, raw / "demonstrations" / demo,
            raw / "demonstrations" / "demonstrations" / demo,
            raw / "autodl-fs" / "weblinx_data" / "demonstrations" / demo]


def find(raw, demo, relative):
    found = [runtime.inside(folder, relative) for folder in folders(raw, demo)
             if runtime.inside(folder, relative).is_file()]
    if not found:
        return None
    if len(found) > 1 and len({runtime.sha256(p) for p in found}) != 1:
        raise ValueError(f"Conflicting official evidence {demo}/{relative}")
    return found[0]


def events(raw, demo):
    path = find(raw, demo, "replay.json")
    if path is None:
        return None, None
    with path.open(encoding="utf-8") as stream:
        rows = json.load(stream)["data"]
    if not isinstance(rows, list):
        raise ValueError(f"Invalid replay {demo}")
    return rows, path


def official_event(rows, turn, uid, intent):
    if not 0 <= turn < len(rows):
        raise ValueError("Official turn out of range")
    event = rows[turn]
    action = event.get("action") or {}
    args = action.get("arguments") or {}
    target = ((args.get("element") or {}).get("attributes") or {}).get("data-webtasks-id")
    actual = NORMALIZE.get(action.get("intent"), action.get("intent"))
    if event.get("type") != "browser" or target != uid or actual != intent:
        raise ValueError(f"Official event alignment mismatch at turn {turn}")
    return event


def page_name(event):
    page = (event.get("state") or {}).get("page")
    if page is None:
        return None
    if not isinstance(page, str) or not re.fullmatch(r"page-\d+-\d+\.html", page):
        raise ValueError(f"Noncanonical official page reference {page!r}")
    return page


def read_html(path):
    data = Path(path).read_bytes()
    try:
        return data.decode("utf-8"), {"encoding": "utf-8"}
    except UnicodeDecodeError:
        # Some official pages encode UTF-16 surrogate units as WTF-8.
        text = data.decode("utf-8", errors="surrogatepass")
        if text.encode("utf-8", errors="surrogatepass") != data:
            raise ValueError(f"HTML decoding altered source bytes: {path}")
        return text, {"encoding": "utf-8-surrogatepass", "source_bytes_preserved": True}


def navigation_hosts(rows):
    hosts = []
    for event in rows:
        action = event.get("action") or {}
        args = action.get("arguments") or {}
        meta = args.get("metadata") or {}
        urls = [meta.get("url")]
        if action.get("intent") in {"load", "navigate", "goTo", "goto"}:
            urls.append(args.get("url"))
        for value in urls:
            if isinstance(value, str):
                parsed = urlparse(value)
                if parsed.scheme in {"http", "https"} and parsed.hostname:
                    hosts.append(parsed.hostname.lower())
    return hosts
