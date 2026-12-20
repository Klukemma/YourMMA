"""Re-read every fighter's home base from Wikipedia, and nothing else.

The first harvest (harvest_world.py) read the infobox key `fightingoutof`,
where Template:Infobox martial artist names the field `fighting_out_of`, so 9
of 2,664 profiles held a home base. fighter_profile.fighting_out_of now reads
the field. This fetches the article each profile was read from (its `page`),
following redirects, and rewrites `fighting_out_of` alone. Every other field
- teams, trainers, ranks, the fighter-to-page match - stays as the first
harvest left it, so nothing that reads them changes.

Each row refreshed gains `fighting_out_of_read`, the UTC date of the read: a
home base is what the article says that day, not at any past fight. A page
that cannot be fetched keeps its old value and gains no date. The file is
written only when at least MIN_FETCHED of the pages came back, so a failing
API cannot blank the file.

    python engine/refresh_profiles.py              (needs network, ~5 minutes)
    python engine/refresh_profiles.py --limit 30   (smoke test; writes nothing)
"""

import argparse
import gzip
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

from fighter_profile import fighting_out_of, infobox

PROFILES = ENGINE / "data" / "fighter_profiles.jsonl.gz"
BATCH = 15            # fighter pages are long; the API caps a response
MIN_FETCHED = 0.95


def read_profiles(path=PROFILES):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_profiles(rows, path=PROFILES):
    """Atomically: a reader never sees half a file."""
    tmp = Path(str(path) + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def fetch(titles, get=None):
    """{requested title: wikitext} for the titles that exist, following the
    API's normalisation, redirects and continuation."""
    if get is None:
        from check_fight_changes import get
    out = {}
    for start in range(0, len(titles), BATCH):
        chunk = titles[start:start + BATCH]
        params = {"action": "query", "prop": "revisions", "rvslots": "main",
                  "rvprop": "content", "redirects": 1, "titles": "|".join(chunk)}
        renamed, texts, extra = {}, {}, {}
        for _ in range(BATCH + 1):
            body = get({**params, **extra})
            query = body.get("query", {})
            for kind in ("normalized", "redirects"):
                for step in query.get(kind, []):
                    renamed[step["from"]] = step["to"]
            for page in query.get("pages", {}).values():
                revisions = page.get("revisions")
                if revisions and "slots" in revisions[0]:
                    texts[page["title"]] = revisions[0]["slots"]["main"]["*"]
            if "continue" not in body:
                break
            extra = body["continue"]
        for title in chunk:
            final, seen = title, set()
            while final in renamed and final not in seen:
                seen.add(final)
                final = renamed[final]
            if final in texts:
                out[title] = texts[final]
    return out


def refresh(rows, texts, today):
    """New rows with `fighting_out_of` re-read from `texts` (keyed by page),
    and counts of what changed."""
    out, counts = [], {"rows": len(rows), "fetched": 0, "with_home": 0,
                       "was_with_home": 0, "changed": 0, "not_fetched": 0}
    for row in rows:
        new = dict(row)
        counts["was_with_home"] += bool(row.get("fighting_out_of"))
        text = texts.get(row["page"])
        if text is None:
            counts["not_fetched"] += 1
        else:
            counts["fetched"] += 1
            new["fighting_out_of"] = fighting_out_of(infobox(text))
            new["fighting_out_of_read"] = today
            counts["changed"] += new["fighting_out_of"] != row.get("fighting_out_of", "")
        counts["with_home"] += bool(new.get("fighting_out_of"))
        out.append(new)
    return out, counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=0,
                        help="only the first N profiles, and write nothing")
    args = parser.parse_args(argv)
    rows = read_profiles()
    if args.limit:
        rows = rows[:args.limit]
    pages = sorted({r["page"] for r in rows})
    print(f"  {len(rows):,} profiles, {len(pages):,} pages to read", flush=True)
    texts = fetch(pages)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new, counts = refresh(rows, texts, today)
    for key, value in counts.items():
        print(f"  {key:<16}{value:>7,}")
    share = counts["fetched"] / max(counts["rows"], 1)
    if share < MIN_FETCHED:
        print(f"  only {share:.1%} of pages fetched (need {MIN_FETCHED:.0%}); nothing written")
        return 1
    if args.limit:
        for row in new[:10]:
            print(f"    {row['fighter']:<28}{row['fighting_out_of']}")
        print("  --limit: nothing written")
        return 0
    write_profiles(new)
    print(f"  wrote {PROFILES.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
