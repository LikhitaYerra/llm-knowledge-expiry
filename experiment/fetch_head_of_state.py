"""Fetch dated current and previous heads of state from Wikidata."""

import json
from datetime import date
import requests

SPARQL = """
SELECT ?country ?countryLabel ?person ?personLabel ?start ?end ?rank WHERE {
  ?country wdt:P31 wd:Q3624078 .
  ?country p:P35 ?stmt .
  ?stmt ps:P35 ?person .
  OPTIONAL { ?stmt pq:P580 ?start . }
  OPTIONAL { ?stmt pq:P582 ?end . }
  ?stmt wikibase:rank ?rank .
  FILTER NOT EXISTS { ?country wdt:P576 [] . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en" . }
}
"""

response = requests.get(
    "https://query.wikidata.org/sparql",
    params={"query": SPARQL, "format": "json"},
    headers={"User-Agent": "wiml-aging-curves/0.2 (research prototype)"},
    timeout=120,
)
response.raise_for_status()
rows = response.json()["results"]["bindings"]

by_country = {}
for row in rows:
    entry = {
        "country": row["countryLabel"]["value"],
        "current": row["personLabel"]["value"],
        "start": row.get("start", {}).get("value"),
        "end": row.get("end", {}).get("value"),
        "rank": row["rank"]["value"].split("#")[-1],
    }
    by_country.setdefault(row["country"]["value"], []).append(entry)

facts = []
snapshot = date(2026, 8, 23)
for statements in by_country.values():
    dated = [s for s in statements if s["start"]]
    for statement in dated:
        statement["start_date"] = date.fromisoformat(statement["start"][:10])
        statement["end_date"] = (
            date.fromisoformat(statement["end"][:10])
            if statement["end"] else None
        )
    active = [
        s for s in dated
        if s["start_date"] <= snapshot
        and (s["end_date"] is None or s["end_date"] >= snapshot)
    ]
    if not active:
        continue
    current = max(active, key=lambda s: s["start_date"])
    if current["country"].startswith("Q") and current["country"][1:].isdigit():
        continue
    if current["current"].startswith("Q") and current["current"][1:].isdigit():
        continue

    ended = [
        s for s in dated
        if s["end_date"] and s["end_date"] <= snapshot
        and s["current"] != current["current"]
    ]
    previous = max(ended, key=lambda s: s["end_date"]) if ended else None
    facts.append({
        "relation": "head of state",
        "country": current["country"],
        "current": current["current"],
        "start": current["start"][:10],
        "previous": previous["current"] if previous else None,
        "previous_end": previous["end"][:10] if previous else None,
    })

facts.sort(key=lambda f: f["start"])
with open("facts_head_of_state.json", "w") as file:
    json.dump(facts, file, indent=1, ensure_ascii=False)

print(f"{len(facts)} dated head-of-state facts")
print("oldest:", facts[0])
print("newest:", facts[-1])
