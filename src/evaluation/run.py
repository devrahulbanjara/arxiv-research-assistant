"""Run the eval set through the live pipeline and report the scores.

Needs the same setup as the API: a populated Qdrant collection, the local
BGE models and a Gemini key (each case costs a few free-tier calls).

Usage:
    uv run python -m src.evaluation.run
    uv run python -m src.evaluation.run --cases evals/seed.jsonl -k 5
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

from loguru import logger
from qdrant_client import QdrantClient
from src.core.config import settings
from src.evaluation.dataset import EvalCase, load_cases
from src.evaluation.scoring import CaseResult, score_case, summarize
from src.main import build_reasoning_engine
from src.retrieval.reasoning import ReasoningEngine

DEFAULT_CASES = Path("evals/seed.jsonl")
DEFAULT_RESULTS_DIR = Path("evals/results")


def evaluate(
    engine: ReasoningEngine, cases: list[EvalCase], k: int
) -> list[CaseResult]:
    results = []
    for case in cases:
        started = perf_counter()
        response = engine.answer(case.query)
        latency_ms = (perf_counter() - started) * 1000
        result = score_case(case, response, latency_ms, k)
        logger.info("eval case | {}", result.model_dump_json())
        results.append(result)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("-k", type=int, default=5, help="Cutoff for recall/nDCG")
    parser.add_argument("--out", type=Path, help="Where to write the JSON report")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    qdrant = QdrantClient(
        url=settings.qdrant.url, api_key=settings.qdrant.api_key or None
    )
    try:
        results = evaluate(build_reasoning_engine(qdrant), cases, args.k)
    finally:
        qdrant.close()
    summary = summarize(results, args.k)

    out = args.out or DEFAULT_RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "cases_file": str(args.cases),
        "summary": summary,
        "results": [result.model_dump() for result in results],
    }
    out.write_text(json.dumps(report, indent=2))

    for name, value in summary.items():
        shown = (
            "n/a"
            if value is None
            else f"{value:.3f}"
            if isinstance(value, float)
            else value
        )
        print(f"{name:<22} {shown}")
    print(f"\nFull report: {out}")


if __name__ == "__main__":
    main()
