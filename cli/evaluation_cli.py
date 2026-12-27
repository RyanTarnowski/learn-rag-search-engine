import argparse

from lib.hybrid_search import HybridSearch
from lib.search_utils import DATA_PATH, GOLDEN_DATA_PATH, import_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit
    data = import_data(GOLDEN_DATA_PATH)
    docs = import_data(DATA_PATH)
    hs = HybridSearch(docs)

    print(f"k={limit}\n")
    for case in data:
        results = hs.rrf_search(case['query'], 60, limit)
        titles = [d['title'] for d in results]

        total_retrieved = len(titles)
        relevant_retrieved = 0

        for title in titles:
            if title in case['relevant_docs']:
                relevant_retrieved += 1

        precision = relevant_retrieved / total_retrieved
        recall = relevant_retrieved / len(case['relevant_docs'])
        f1 = 2 * (precision * recall) / (precision + recall)

        print(f"- Query: {case['query']}")
        print(f"  - Precision@{limit}: {precision:.4f}")
        print(f"  - Recall@{limit}: {recall:.4f}")
        print(f"  - F1 Score: {f1:.4f}")
        print(f"  - Retrieved: {titles}")
        print(f"  - Relevant: {case['relevant_docs']}\n")

if __name__ == "__main__":
    main()
