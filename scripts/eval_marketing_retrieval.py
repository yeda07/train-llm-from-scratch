"""Evaluate evidence retrieval and out-of-domain abstention without loading the LLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.retrieval.marketing import MarketingKnowledgeBase, is_marketing_query


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--knowledge", default="data/knowledge/marketing_chunks.jsonl")
    parser.add_argument("--cases", default="config/marketing_retrieval_eval.json")
    parser.add_argument("--min-hit-rate", type=float, default=0.75)
    parser.add_argument("--min-rejection-rate", type=float, default=0.75)
    args = parser.parse_args()

    knowledge = MarketingKnowledgeBase.from_jsonl(args.knowledge)
    cases_path = Path(args.cases)
    case_text = cases_path.read_text(encoding="utf-8")
    cases = (
        json.loads(case_text)
        if cases_path.suffix == ".json"
        else [json.loads(line) for line in case_text.splitlines() if line]
    )
    retrieval_total = retrieval_hits = rejection_total = rejection_hits = 0

    for case in cases:
        results = knowledge.search(case["question"]) if is_marketing_query(case["question"]) else []
        if case.get("reject"):
            rejection_total += 1
            ok = not results
            rejection_hits += int(ok)
            print(f"{'PASS' if ok else 'FAIL'} reject | {case['question']}")
            continue
        retrieval_total += 1
        expected = case["expected_title"].casefold()
        titles = [result.chunk.title for result in results]
        ok = any(title.casefold() == expected for title in titles)
        retrieval_hits += int(ok)
        print(f"{'PASS' if ok else 'FAIL'} retrieve | {case['question']} -> {titles}")

    hit_rate = retrieval_hits / max(1, retrieval_total)
    rejection_rate = rejection_hits / max(1, rejection_total)
    print(f"retrieval_hit_at_3={hit_rate:.3f} ({retrieval_hits}/{retrieval_total})")
    print(f"out_of_domain_rejection={rejection_rate:.3f} ({rejection_hits}/{rejection_total})")
    if hit_rate < args.min_hit_rate or rejection_rate < args.min_rejection_rate:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
