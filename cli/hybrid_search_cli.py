import argparse

from lib.search_utils import ALPHA, LIMIT
from lib.hybrid_search import normalize, normalized_scores, weighted_search_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize search result scores")
    normalize_parser.add_argument("scores", type=float, nargs="*", help="list of scores")

    weighte_search_parser = subparsers.add_parser("weighted-search", help="Search movies using full BM25 scoring")
    weighte_search_parser.add_argument("query", type=str, help="Search query")
    weighte_search_parser.add_argument("--alpha", type=float, nargs="?", default=ALPHA, help="Result set alpha")
    weighte_search_parser.add_argument("--limit", type=int, nargs="?", default=LIMIT, help="Result set limit")
    

    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalized_scores(args.scores)

        case "weighted-search":
           weighted_search_results(args.query, args.alpha, args.limit) 

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
