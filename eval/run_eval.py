"""Measure retrieval quality on a hand-labelled question set.

    python -m eval.run_eval
    python -m eval.run_eval --k 3 --eval-file eval/eval_set.json

Runs every question twice, with and without metadata filtering, so you can see
what the filtering step is worth. No LLM calls, so no API key is needed.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from statistics import mean

from src.config import Settings
from src.metrics import hit_at_k, reciprocal_rank
from src.pipeline import JobSearchRAG


def load_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    usable = [c for c in cases if c.get("expected_job_ids") or c.get("expect_no_results")]
    skipped = len(cases) - len(usable)
    if skipped:
        print(f"Skipping {skipped} question(s) with no expected_job_ids yet.")
    if not usable:
        raise SystemExit("No labelled questions. Fill in expected_job_ids in the eval file first.")
    return usable


def evaluate(rag: JobSearchRAG, cases: list[dict], k: int, use_filters: bool) -> dict:
    hits, rrs, no_match_correct, no_match_total, rows = [], [], 0, 0, []
    for case in cases:
        _, results = rag.retrieve(case["question"], use_filters=use_filters)
        retrieved = [rag.job_id(r) for r in results]

        if case.get("expect_no_results"):
            no_match_total += 1
            ok = not retrieved
            no_match_correct += ok
            rows.append((case["question"], "no-match", "pass" if ok else f"got {retrieved[:3]}"))
            continue

        expected = set(case["expected_job_ids"])
        h, rr = hit_at_k(retrieved, expected, k), reciprocal_rank(retrieved, expected)
        hits.append(h)
        rrs.append(rr)
        rows.append((case["question"], f"hit@{k}={h:.0f} rr={rr:.2f}", f"top: {retrieved[:3]}"))

    return {
        f"hit@{k}": mean(hits) if hits else None,
        "mrr": mean(rrs) if rrs else None,
        "no_match_accuracy": (no_match_correct / no_match_total) if no_match_total else None,
        "details": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", default="eval/eval_set.json")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--show-details", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    cases = load_cases(Path(args.eval_file))
    rag = JobSearchRAG.from_settings(Settings.from_env(), with_llm=False)

    report = {}
    for label, use_filters in (("semantic only", False), ("filters + semantic", True)):
        result = evaluate(rag, cases, args.k, use_filters)
        report[label] = {key: value for key, value in result.items() if key != "details"}
        if args.show_details:
            print(f"\n--- {label} ---")
            for question, score, note in result["details"]:
                print(f"{score:<20} {question}  ({note})")

    print(f"\n{len(cases)} questions, k={args.k}\n")
    print(f"{'setup':<22}{'hit@' + str(args.k):>10}{'MRR':>10}{'no-match':>10}")
    for label, metrics in report.items():
        cells = [metrics[f"hit@{args.k}"], metrics["mrr"], metrics["no_match_accuracy"]]
        print(f"{label:<22}" + "".join(f"{c:>10.2f}" if c is not None else f"{'-':>10}" for c in cells))

    out = Path("eval/results.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
