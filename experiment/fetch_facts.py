"""Fetch dated head-of-government facts from Wikidata.

For each sovereign state, records the current head of government (with the
date they took office) and the previous one (the stale answer a model with an
old training cutoff might give).
"""

import json
import requests

SPARQL = """
SELECT ?country ?countryLabel ?hog ?hogLabel ?start ?end ?rank WHERE {
  ?country wdt:P31 wd:Q3624078 .
  ?country p:P6 ?stmt .
  ?stmt ps:P6 ?hog .
  OPTIONAL { ?stmt pq:P580 ?start . }
  OPTIONAL { ?stmt pq:P582 ?end . }
  ?stmt wikibase:rank ?rank .
  FILTER NOT EXISTS { ?country wdt:P576 [] . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en" . }
}
"""

resp = requests.get(
    "https://query.wikidata.org/sparql",
    params={"query": SPARQL, "format": "json"},
    headers={"User-Agent": "wiml-aging-curves/0.1 (research prototype)"},
    timeout=120,
)
resp.raise_for_status()
rows = resp.json()["results"]["bindings"]

by_country = {}
for r in rows:
    c = r["country"]["value"]
    entry = {
        "country": r["countryLabel"]["value"],
        "hog": r["hogLabel"]["value"],
        "start": r.get("start", {}).get("value"),
        "end": r.get("end", {}).get("value"),
        "rank": r["rank"]["value"].split("#")[-1],
    }
    by_country.setdefault(c, []).append(entry)

facts = []
for c, stmts in by_country.items():
    # Current holder: preferred rank if present, else a normal-rank
    # statement with no end date.
    preferred = [s for s in stmts if s["rank"] == "PreferredRank"]
    open_ended = [s for s in stmts if s["end"] is None and s["rank"] == "NormalRank"]
    current = None
    if preferred:
        current = max(preferred, key=lambda s: s["start"] or "")
    elif len(open_ended) == 1:
        current = open_ended[0]
    if current is None or not current["start"]:
        continue
    # Skip country items whose label is a QID (no English label)
    if current["country"].startswith("Q") and current["country"][1:].isdigit():
        continue

    ended = [s for s in stmts if s["end"] and s["hog"] != current["hog"]]
    prev = max(ended, key=lambda s: s["end"]) if ended else None

    facts.append(
        {
            "country": current["country"],
            "current_hog": current["hog"],
            "start": current["start"][:10],
            "prev_hog": prev["hog"] if prev else None,
            "prev_end": prev["end"][:10] if prev else None,
        }
    )

facts.sort(key=lambda f: f["start"])
with open("facts.json", "w") as f:
    json.dump(facts, f, indent=1, ensure_ascii=False)

print(f"{len(facts)} countries with dated current head of government")
print("oldest:", facts[0])
print("newest:", facts[-1])
