import json
import pathlib
import sys

sys.path.insert(0, "/Users/sandro/PycharmProjects/ideagent_search/benchmarks")
cache = json.loads(pathlib.Path("/private/tmp/compare_cache.json").read_text())
for q, rows in cache["hits"]["searxng"].items():
    print("\n##", q)
    for i, (t, u, s, p) in enumerate(rows):
        page = cache["pages"].get(u, "absent")
        state = (
            "not-fetched"
            if page == "absent"
            else ("FAILED" if page is None else f"ok {len(page) // 1000}k")
        )
        print(f"  {i} {state:12} snip={len(s):3} {u[:70]}")
print("\n## tavily passage sizes")
for q, rows in cache["hits"]["tavily"].items():
    print(q[:40], [len(r[2]) for r in rows])
