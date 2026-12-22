"""What Wikipedia says about the PFL's next cards (P1-02): saves the pages
the PFL card reader will parse, as test fixtures, and reports what is on
them. Nothing reads its output but the tests.

  * "List of PFL events" - its scheduled events, and the article each
    one links to;
  * this year's and next year's "<year> in Professional Fighters League"
    season pages, which hold fight cards for events without their own
    article.

Each page's wikitext goes to engine/tests/fixtures/wiki/pfl/<slug>.txt;
the report (headings, how many {{MMAevent bout}} templates, how many not
yet fought) to engine/tests/fixtures/wiki/pfl/report.json. Never raises:
a failure is written into the report.

    python engine/probe_pfl.py
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))
OUT = ENGINE / "tests" / "fixtures" / "wiki" / "pfl"
LIST = "List of PFL events"
MAX_EVENTS = 6


def slug(title):
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:80]


def section(text, name):
    """The wikitext of the first == heading == containing `name`, up to the
    next heading of the same or a higher level."""
    m = re.search(r"^(=+)\s*[^=\n]*" + re.escape(name) + r"[^=\n]*\1\s*$", text or "", re.I | re.M)
    if not m:
        return ""
    level = len(m.group(1))
    rest = text[m.end():]
    nxt = re.search(r"^={1,%d}[^=].*?={1,%d}\s*$" % (level, level), rest, re.M)
    return rest[:nxt.start()] if nxt else rest


def links(text):
    return [m.group(1).strip() for m in re.finditer(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]", text or "")]


def describe(text):
    from check_card import scheduled_bouts
    heads = [h.strip("= ").strip() for h in re.findall(r"^=+[^=\n]+=+\s*$", text or "", re.M)]
    return {"chars": len(text or ""), "headings": heads[:60],
            "bout_templates": len(re.findall(r"\{\{\s*MMAevent bout", text or "", re.I)),
            "scheduled_bouts": len(scheduled_bouts(text))}


def probe(fetch_many=None, now=None, out_dir=OUT, log=print):
    if fetch_many is None:
        from check_fight_changes import fetch_many
    now = now or datetime.now(timezone.utc)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"run_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "pages": {}, "errors": []}
    years = [now.year, now.year + 1]
    titles = [LIST] + [f"{y} in Professional Fighters League" for y in years]
    pages = {}
    try:
        pages.update(fetch_many(titles))
    except Exception as err:                       # noqa: BLE001
        report["errors"].append(f"{err.__class__.__name__}: {str(err)[:200]}")
    scheduled = section(pages.get(LIST, ""), "Scheduled")
    report["scheduled_links"] = [t for t in links(scheduled)
                                 if re.search(r"PFL|Professional Fighters", t)][:MAX_EVENTS]
    if report["scheduled_links"]:
        try:
            pages.update(fetch_many(report["scheduled_links"]))
        except Exception as err:                   # noqa: BLE001
            report["errors"].append(f"events: {err.__class__.__name__}: {str(err)[:200]}")
    for title, text in pages.items():
        (out_dir / f"{slug(title)}.txt").write_text(text)
        report["pages"][title] = describe(text)
    report["missing"] = [t for t in titles + report["scheduled_links"] if t not in pages]
    (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    log(f"pfl: {len(pages)} pages, scheduled links {report['scheduled_links']}, "
        f"missing {report['missing']}, errors {report['errors'][:2]}")
    for t, d in report["pages"].items():
        log(f"  {t}: {d['bout_templates']} bout templates, {d['scheduled_bouts']} not yet fought")
    return report


if __name__ == "__main__":
    probe()
