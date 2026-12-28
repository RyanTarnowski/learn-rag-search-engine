import argparse

from lib.search_utils import ALPHA, K_WEIGHT, LIMIT
from lib.hybrid_search import normalize, normalized_scores, rrf_search_results, weighted_search_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize search result scores")
    normalize_parser.add_argument("scores", type=float, nargs="*", help="list of scores")

    weighted_search_parser = subparsers.add_parser("weighted-search", help="Search movies using weighted hybrid scoring")
    weighted_search_parser.add_argument("query", type=str, help="Search query")
    weighted_search_parser.add_argument("--alpha", type=float, nargs="?", default=ALPHA, help="Result set alpha")
    weighted_search_parser.add_argument("--limit", type=int, nargs="?", default=LIMIT, help="Result set limit")
    

    rrf_search_parser = subparsers.add_parser("rrf-search", help="Search movies using rrf scoring")
    rrf_search_parser.add_argument("query", type=str, help="Search query")
    rrf_search_parser.add_argument("--k", type=float, nargs="?", default=K_WEIGHT, help="Result set ranking weight")
    rrf_search_parser.add_argument("--limit", type=int, nargs="?", default=LIMIT, help="Result set limit")
    rrf_search_parser.add_argument("--enhance", type=str, choices=['spell', 'rewrite', 'expand'], default='none', help="Query enhancement method")
    rrf_search_parser.add_argument("--rerank-method", type=str, choices=['individual', 'batch', 'cross_encoder'], default='none', help="Query rerank method")
    rrf_search_parser.add_argument("--evaluate", action=argparse.BooleanOptionalAction, default=False, help="Flag to set evaluation of results to on or off")
    
    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalized_scores(args.scores)

        case "weighted-search":
           weighted_search_results(args.query, args.alpha, args.limit) 

        case "rrf-search":
            rrf_search_results(args.query, args.k, args.limit, args.enhance, args.rerank_method, args.evaluate)

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
