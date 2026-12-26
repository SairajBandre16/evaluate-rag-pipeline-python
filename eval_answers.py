"""Score the answers of rag.py with a local LLM judge: correctness, faithfulness, refusals.

  python eval_answers.py generate -k 4         # run rag.py on every question -> answers.json
  python eval_answers.py judge                 # grade answers.json -> judged.json + summary
  python eval_answers.py judge --model MODEL --out FILE   # try another judge
Answers are generated once and saved, so you can change the judge without re-running RAG.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ValidationError

import rag
from testset import ANSWERABLE, UNANSWERABLE

JUDGE_MODEL = "qwen3:4b-instruct-2507-q4_K_M"  # not the model that wrote the answers
IDK = re.compile(r"\bI (don't|do not) know\b", re.I)


class Correctness(BaseModel):
    reason: str  # asked for first, so the verdict comes after the reasoning
    verdict: Literal["correct", "incorrect"]


class Claim(BaseModel):
    claim: str
    quote: str  # copied from the sources before the verdict: this is where the judge "looks"
    source: int | None
    supported: bool


class Faithfulness(BaseModel):
    claims: list[Claim]  # every claim gets its own check; the verdict is computed in Python


CORRECTNESS_PROMPT = """You grade answers to questions about a set of documents.
Compare the ANSWER with the REFERENCE answer. The answer is correct if it states the
fact the reference gives (other wording, extra detail and rounding are fine) and does
not contradict it. If the answer gives a different number or fact, or says it does
not know, it is incorrect. Do not use your own knowledge.

QUESTION: {q}
REFERENCE: {ref}
ANSWER: {answer}"""

FAITHFULNESS_PROMPT = """You check an answer against the sources it was written from.
Split the ANSWER into its factual claims. For each claim, copy the words from the
SOURCES that state it as quote (at most 40 words, empty if there is none) and the
number of that source (null if none). supported is true only if the quote says the
same thing: same numbers, same names, same meaning. Citations like [2] are not claims.
Ignore whether a claim is true in the real world: only the sources count.

SOURCES:
{sources}

ANSWER: {answer}"""


def generate(client: rag.Client, k: int, out: Path) -> None:
    index = rag.load_index()
    cases = [dict(c, answerable=True) for c in ANSWERABLE]
    cases += [{"q": q, "answerable": False} for q in UNANSWERABLE]
    rows, start = [], time.perf_counter()
    for case in cases:
        hits = rag.search(client, index, case["q"], k)
        reply = rag.answer(client, case["q"], hits)
        rows.append(dict(case, answer=reply, sources=[c["text"] for _, c in hits]))
        print(f"{len(rows):>2}. {reply[:90]!r}")
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{len(rows)} answers in {time.perf_counter() - start:.0f} s -> {out}")


def ask_judge(client: rag.Client, model: str, prompt: str, schema: type[BaseModel]):
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        format=schema.model_json_schema(),  # Ollama constrains the output to this schema
        options={"temperature": 0, "num_ctx": 8192, "num_predict": 1024},  # cap runaway output
        keep_alive="10m",
    )
    return schema.model_validate_json(response.message.content)


def judge(client: rag.Client, model: str, answers: Path, out: Path) -> None:
    rows = json.loads(answers.read_text(encoding="utf-8"))
    start = time.perf_counter()
    for n, row in enumerate(rows, 1):
        refused = bool(IDK.search(row["answer"]))
        row["refused"] = refused
        try:
            if row["answerable"] and not refused:
                c = ask_judge(client, model, CORRECTNESS_PROMPT.format(
                    q=row["q"], ref=row["ref"], answer=row["answer"]), Correctness)
                row["correct"], row["correct_reason"] = c.verdict == "correct", c.reason
            else:  # a refusal is never correct; no judge call needed
                row["correct"] = False
            if not refused:  # faithfulness: only answers that claim something
                sources = "\n\n".join(f"[{i}] {s}" for i, s in enumerate(row["sources"], 1))
                f = ask_judge(client, model, FAITHFULNESS_PROMPT.format(
                    sources=sources, answer=row["answer"]), Faithfulness)
                row["unsupported"] = [c.claim for c in f.claims if not c.supported]
                row["faithful"] = not row["unsupported"]
        except (ValidationError, httpx.TimeoutException) as exc:  # cut-off JSON or a stuck call
            row["judge_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        print(f"{n:>2}. correct={row.get('correct', '?')!s:5} "
              f"faithful={row.get('faithful', '-')!s:5} {row['q'][:60]}")
        out.write_text(json.dumps(rows[:n], indent=1), encoding="utf-8")  # keep partial results
    summary(rows, time.perf_counter() - start)


def summary(rows: list[dict], seconds: float) -> None:
    errors = [r for r in rows if "judge_error" in r]
    rows = [r for r in rows if "judge_error" not in r]  # count only what was judged
    ans = [r for r in rows if r["answerable"]]
    off = [r for r in rows if not r["answerable"]]
    claimed = [r for r in rows if not r["refused"]]
    print(f"\ncorrect {sum(r['correct'] for r in ans)}/{len(ans)}, "
          f"faithful {sum(r['faithful'] for r in claimed)}/{len(claimed)} answers, "
          f"refused {sum(r['refused'] for r in off)}/{len(off)} off-topic and "
          f"{sum(r['refused'] for r in ans)}/{len(ans)} answerable, "
          f"{seconds / (len(rows) + len(errors)):.1f} s per question, "
          f"{len(errors)} judge errors")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("-k", type=int, default=4)
    gen.add_argument("--out", type=Path, default=Path("answers.json"))
    jud = sub.add_parser("judge")
    jud.add_argument("--model", default=JUDGE_MODEL)
    jud.add_argument("--answers", type=Path, default=Path("answers.json"))
    jud.add_argument("--out", type=Path, default=Path("judged.json"))
    args = parser.parse_args()

    client = rag.Client(timeout=300)
    if args.command == "generate":
        generate(client, args.k, args.out)
    else:
        judge(client, args.model, args.answers, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
