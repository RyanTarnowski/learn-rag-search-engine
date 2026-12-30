import argparse

from lib.hybrid_search import HybridSearch
from lib.search_utils import DATA_PATH, K_WEIGHT, LIMIT, import_data
from test_llm import rag_query_generation, rag_query_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser("rag", help="Perform RAG (search + generate answer)")
    rag_parser.add_argument("query", type=str, help="Search query for RAG")
    rag_parser.add_argument("--limit", type=int, default=LIMIT, help="# of results to return")

    sum_parser = subparsers.add_parser("summarize", help="Perform RAG (search + generate summary)")
    sum_parser.add_argument("query", type=str, help="Search query for RAG")
    sum_parser.add_argument("--limit", type=int, default=LIMIT, help="# of results to return")

    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query
            docs = import_data(DATA_PATH)
            hs = HybridSearch(docs)
            results = hs.rrf_search(query, K_WEIGHT, args.limit)
            rag_response = rag_query_generation(query, results)

            print('Search Results:')

            for result in results:
                print(f'- {result['title']}')

            print('\nRAG Response:')
            print(f'{rag_response}')

        case "summarize":
            query = args.query
            docs = import_data(DATA_PATH)
            hs = HybridSearch(docs)
            results = hs.rrf_search(query, K_WEIGHT, args.limit)
            rag_response = rag_query_summary(query, results)

            print('Search Results:')

            for result in results:
                print(f'- {result['title']}')

            print('\nLLM Summary:')
            print(f'{rag_response}')

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
