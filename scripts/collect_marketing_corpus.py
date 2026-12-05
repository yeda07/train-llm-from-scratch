"""Collect a traceable Spanish digital-marketing corpus from Wikimedia projects."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import requests
from tqdm import tqdm


API_URL = "https://es.wikipedia.org/w/api.php"
LICENSE = "CC BY-SA 4.0; attribution through the source URL and page history"
USER_AGENT = (
    "train-llm-from-scratch/0.1 "
    "(educational corpus builder; https://github.com/FareedKhan-dev/train-llm-from-scratch)"
)


def api_get(session: requests.Session, params: dict, retries: int = 8) -> dict:
    params = {"format": "json", "formatversion": 2, "maxlag": 5, **params}
    for attempt in range(retries):
        response = session.get(API_URL, params=params, timeout=45)
        if response.status_code == 429:
            retry_after = int(response.headers.get("retry-after", 2 ** attempt))
            time.sleep(min(60, retry_after + 1))
            continue
        if response.status_code >= 500:
            time.sleep(min(30, 2 ** attempt))
            continue
        response.raise_for_status()
        payload = response.json()
        if payload.get("error", {}).get("code") == "maxlag":
            time.sleep(min(30, 2 ** attempt))
            continue
        time.sleep(0.25)
        return payload
    raise RuntimeError(f"MediaWiki API failed after {retries} attempts: {params}")


def category_members(session: requests.Session, category: str):
    continuation: dict = {}
    while True:
        payload = api_get(session, {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmnamespace": "0|14",
            "cmtype": "page|subcat",
            "cmlimit": "max",
            **continuation,
        })
        yield from payload.get("query", {}).get("categorymembers", [])
        continuation = payload.get("continue", {})
        if not continuation:
            break


def discover_pages(
    session: requests.Session,
    seeds: list[str],
    max_depth: int,
    max_pages: int,
    max_categories: int,
) -> tuple[list[int], list[str]]:
    queue = deque((category, 0) for category in seeds)
    seen_categories: set[str] = set()
    pages: dict[int, str] = {}
    progress = tqdm(total=max_pages, unit="page", desc="Discovering")
    while queue and len(pages) < max_pages and len(seen_categories) < max_categories:
        category, depth = queue.popleft()
        if category in seen_categories:
            continue
        seen_categories.add(category)
        for member in category_members(session, category):
            if member["ns"] == 0:
                before = len(pages)
                pages[int(member["pageid"])] = category
                progress.update(len(pages) - before)
                if len(pages) >= max_pages:
                    break
            elif member["ns"] == 14 and depth < max_depth:
                queue.append((member["title"], depth + 1))
    progress.close()
    return list(pages), sorted(seen_categories)


def chunks(values: list[int], size: int = 20):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def fetch_pages(session: requests.Session, page_ids: list[int]):
    # TextExtracts limits full-article extraction to one page per request.
    for batch in chunks(page_ids, size=1):
        payload = api_get(session, {
            "action": "query",
            "pageids": "|".join(map(str, batch)),
            "prop": "extracts|info",
            "explaintext": 1,
            "exlimit": "max",
            "exsectionformat": "plain",
            "inprop": "url",
            "redirects": 1,
        })
        yield from payload.get("query", {}).get("pages", [])


def split_for(page_id: int, validation_percent: int) -> str:
    bucket = int(hashlib.sha256(str(page_id).encode()).hexdigest()[:8], 16) % 100
    return "validation" if bucket < validation_percent else "train"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topics", default="config/marketing_topics.json")
    parser.add_argument("--output-dir", default="data/raw/marketing")
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--max-pages", type=int, default=5_000)
    parser.add_argument("--max-categories", type=int, default=250)
    parser.add_argument("--min-chars", type=int, default=500)
    parser.add_argument("--validation-percent", type=int, default=2)
    args = parser.parse_args()

    topics = json.loads(Path(args.topics).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    page_ids, visited_categories = discover_pages(
        session,
        topics["seed_categories"],
        args.max_depth,
        args.max_pages,
        args.max_categories,
    )
    retrieved_at = datetime.now(timezone.utc).isoformat()
    writers = {
        split: (output_dir / f"wikipedia_marketing_{split}.jsonl").open("w", encoding="utf-8")
        for split in ("train", "validation")
    }
    counts = {"train": 0, "validation": 0, "skipped": 0}
    hashes: set[str] = set()
    try:
        for page in tqdm(fetch_pages(session, page_ids), total=len(page_ids), unit="page", desc="Fetching"):
            text = (page.get("extract") or "").strip()
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if len(text) < args.min_chars or text_hash in hashes:
                counts["skipped"] += 1
                continue
            hashes.add(text_hash)
            page_id = int(page["pageid"])
            split = split_for(page_id, args.validation_percent)
            record = {
                "id": f"eswiki-{page_id}",
                "text": text,
                "title": page["title"],
                "source": "Wikipedia en español",
                "source_url": page.get("fullurl", f"https://es.wikipedia.org/?curid={page_id}"),
                "license": LICENSE,
                "retrieved_at": retrieved_at,
                "domain": topics["domain"],
                "sha256": text_hash,
            }
            writers[split].write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split] += 1
    finally:
        for writer in writers.values():
            writer.close()

    manifest = {
        "dataset": "wikipedia_es_marketing",
        "domain": topics["domain"],
        "api": API_URL,
        "license": LICENSE,
        "retrieved_at": retrieved_at,
        "seed_categories": topics["seed_categories"],
        "visited_categories": visited_categories,
        "max_depth": args.max_depth,
        "max_pages": args.max_pages,
        "max_categories": args.max_categories,
        "counts": counts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Collected {counts['train']} train + {counts['validation']} validation documents")
    print(f"Skipped {counts['skipped']} short/duplicate documents -> {output_dir}")


if __name__ == "__main__":
    main()
