"""Run a query through the Tavily search API and print the results.

Usage:
    python scripts/tavily_query.py "your query"

Reads TAVILY_API_KEY from the environment or from the project's .env file.
"""

import argparse
import json
import os
import ssl
import sys
import urllib.request
from pathlib import Path

import certifi

TAVILY_URL = "https://api.tavily.com/search"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def load_api_key() -> str:
    key = os.environ.get("TAVILY_API_KEY")
    if key:
        return key
    for line in ENV_FILE.read_text().splitlines():
        if line.startswith("TAVILY_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("TAVILY_API_KEY not found in environment or .env")


def search(query: str, max_results: int) -> dict:
    body = json.dumps(
        {
            "api_key": load_api_key(),
            "query": query,
            "max_results": max_results,
            "include_answer": True,
        }
    ).encode()
    request = urllib.request.Request(
        TAVILY_URL, data=body, headers={"Content-Type": "application/json"}
    )
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query Tavily search.")
    parser.add_argument("query")
    parser.add_argument("--max-results", type=int, default=5)
    args = parser.parse_args()

    data = search(args.query, args.max_results)
    print("ANSWER:", data.get("answer"))
    print()
    for index, result in enumerate(data.get("results", []), start=1):
        print(f"[{index}] {result['title']}")
        print(f"    {result['url']}")
        print(f"    {result['content'][:400]}".replace("\n", " "))
        print()


if __name__ == "__main__":
    sys.exit(main())
