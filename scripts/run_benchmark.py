"""CLI: run strategy benchmarks against the gold QA set."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Run RAG strategy benchmarks")
    parser.add_argument(
        "--strategy",
        default="all",
        help="Strategy or comma-separated list, or 'all'. "
             "Choices: naive,hybrid,reranker,graph,ppr,agentic  "
             "(e.g. --strategy naive,hybrid,reranker)",
    )
    parser.add_argument("--sample", type=int, default=0, help="Number of gold queries (0 = all)")
    parser.add_argument("--recall-k", type=int, default=5)
    parser.add_argument("--ndcg-k", type=int, default=10)
    parser.add_argument(
        "--ragas",
        action="store_true",
        help="Generate LLM answers and run RAGAS metrics (faithfulness, relevancy, context precision)",
    )
    parser.add_argument(
        "--per-type",
        action="store_true",
        help="Break metrics down by query_type (factual/multi_hop/temporal/reasoning)",
    )
    parser.add_argument(
        "--check-faithfulness",
        action="store_true",
        help="Generate LLM answers and run the custom NLI faithfulness gate (mDeBERTa)",
    )
    parser.add_argument(
        "--judge-correctness",
        action="store_true",
        help="Generate LLM answers and LLM-judge them vs answer_ground_truth "
             "(only rows with a reference answer are scored)",
    )
    parser.add_argument(
        "--labeled-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only evaluate gold rows with expected_doc_ids (skip needs_review rows). "
             "On by default; pass --no-labeled-only to include unlabeled rows.",
    )
    parser.add_argument(
        "--subset",
        choices=["topic", "citation", "multi_hop"],
        default=None,
        help="Restrict to one gold-set subset",
    )
    args = parser.parse_args()

    from src.evaluation.benchmark import run_benchmark, STRATEGIES

    if args.strategy == "all":
        strategies = list(STRATEGIES.keys())
    else:
        strategies = [s.strip() for s in args.strategy.split(",") if s.strip()]
        bad = [s for s in strategies if s not in STRATEGIES]
        if bad:
            parser.error(
                f"invalid strategy(ies): {bad}. "
                f"choose from {list(STRATEGIES.keys())} or 'all'"
            )
    n = args.sample if args.sample > 0 else None

    run_benchmark(
        strategies=strategies,
        recall_k=args.recall_k,
        ndcg_k=args.ndcg_k,
        sample_n=n,
        use_ragas=args.ragas,
        per_type_breakdown=args.per_type,
        check_faithfulness=args.check_faithfulness,
        judge_correctness=args.judge_correctness,
        labeled_only=args.labeled_only,
        subset=args.subset,
    )


if __name__ == "__main__":
    main()