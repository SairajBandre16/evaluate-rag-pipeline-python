"""Score the retrieval step of rag.py: hit rate, recall@k and MRR. No LLM calls.

  python eval_retrieval.py            # k = 1, 3, 5, 8, 10; exit 1 if hit rate@5 < MIN_HIT_5
Gold chunks are found by the evidence phrase in each test case, so you label once
and can re-chunk or swap the embedding model without labelling again.
"""

from __future__ import annotations

import re
import sys

import rag
from testset import ANSWERABLE

KS = (1, 3, 5, 8, 10)
MIN_HIT_5 = 0.85  # set from a run you checked by hand; a change that drops below fails


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def gold_ids(chunks: list[dict], case: dict) -> set[int]:
    """Relevant = a chunk of the right post that contains any of the evidence phrases."""
    phrases = [norm(p) for p in case["evidence"]]
    return {i for i, c in enumerate(chunks)
            if c["source"] == case["source"] and any(p in norm(c["text"]) for p in phrases)}


def ranked_ids(client: rag.Client, index: dict, question: str, n: int) -> list[int]:
    query = rag.embed(client, [question], "query")[0]
    scores = index["vectors"] @ query
    return [int(i) for i in (-scores).argsort()[:n]]


def main() -> int:
    client = rag.Client(timeout=120)
    index = rag.load_index()
    chunks = index["chunks"]
    rows = []
    for case in ANSWERABLE:
        gold = gold_ids(chunks, case)
        if not gold:  # a typo in a phrase or a renamed post would silently score 0
            sys.exit(f"No chunk of {case['source']} contains {case['evidence']}")
        ranking = ranked_ids(client, index, case["q"], max(KS))
        first = next((r for r, i in enumerate(ranking, 1) if i in gold), None)
        rows.append({"q": case["q"], "gold": gold, "ranking": ranking, "first": first})

    n = len(rows)
    print(f"{n} questions, {sum(len(r['gold']) for r in rows)} gold chunks "
          f"({sum(len(r['gold']) > 1 for r in rows)} questions have more than one)\n")
    print(" k   hit rate   recall@k   MRR@k")
    for k in KS:
        hit = sum(r["first"] is not None and r["first"] <= k for r in rows) / n
        recall = sum(len(r["gold"] & set(r["ranking"][:k])) / len(r["gold"]) for r in rows) / n
        mrr = sum(1 / r["first"] for r in rows if r["first"] and r["first"] <= k) / n
        print(f"{k:>2}   {hit:8.2f}   {recall:8.2f}   {mrr:5.2f}")

    hit5 = sum(r["first"] is not None and r["first"] <= 5 for r in rows) / n
    print("\nMissed at k=5: is it retrieval or the label? Read the top chunk.")
    for r in rows:
        if r["first"] is None or r["first"] > 5:
            top = chunks[r["ranking"][0]]
            print(f"  [{r['first'] or '-'}] {r['q']}\n      top: {top['text'][:110]}...")
    if hit5 < MIN_HIT_5:
        print(f"\nFAIL: hit rate@5 {hit5:.2f} is below {MIN_HIT_5}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
