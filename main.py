"""Command-line entry point.

    python main.py "remote product manager jobs with kubernetes"
    python main.py "data analyst in pune" --retrieval-only
"""
import argparse
import logging

from src.config import Settings
from src.pipeline import JobSearchRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about the jobs spreadsheet.")
    parser.add_argument("question", help="Natural-language question, typos are fine")
    parser.add_argument("--retrieval-only", action="store_true", help="Show retrieved jobs without calling the LLM")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show debug logs")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    rag = JobSearchRAG.from_settings(Settings.from_env(), with_llm=not args.retrieval_only)

    if args.retrieval_only:
        filters, hits = rag.retrieve(args.question)
        print("Filters:", filters.as_dict() or "none")
        if not hits:
            print("No jobs matched the filters.")
        for hit in hits:
            print(f"{hit.score:.3f}  {rag.job_id(hit)}")
            for text in hit.evidence:
                print("      ", text.replace("\n", " / ")[:160])
        return

    result = rag.answer(args.question)
    print("Filters:", result.filters.as_dict() or "none")
    print()
    print(result.answer)


if __name__ == "__main__":
    main()
