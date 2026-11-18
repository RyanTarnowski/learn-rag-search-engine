import argparse

from keyword_search import displayKeywordSearchResults, keywordSearch
from search_utils import importData


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    args = parser.parse_args()

    match args.command:
        case "search":
            data = importData('./data/movies.json')
            results = keywordSearch(data, args.query, 5)

            print(f"Searching for: {args.query}")
            displayKeywordSearchResults(results)

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
