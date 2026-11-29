import argparse

from search_utils import BM25_B, BM25_K1, BM25_LIMIT
from keyword_search import bm25_idf_command, bm25_search_command, bm25_tf_command, build_command, display_keyword_search_results, idf_command, keyword_search, tf_command, tfidf_commmand 


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    search_parser = subparsers.add_parser("build", help="build movie cache")

    tf_parser = subparsers.add_parser("tf", help="Lookup term frequency")
    tf_parser.add_argument("doc_id", type=str, help="Document to loopup")
    tf_parser.add_argument("term", type=str, help="term to loopup")

    idf_parser = subparsers.add_parser("idf", help="Inverse document frequency")
    idf_parser.add_argument("term", type=str, help="term to loopup")

    tf_idf_parser = subparsers.add_parser("tfidf", help="Lookup term frequency relevance")
    tf_idf_parser.add_argument("doc_id", type=str, help="Document to loopup")
    tf_idf_parser.add_argument("term", type=str, help="term to loopup")

    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF score for a given document ID and term")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 b parameter")

    bm25search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument("limit", type=int, nargs="?", default=BM25_LIMIT, help="Result set limit")
    
    args = parser.parse_args()

    match args.command:
        case "search":
            results = keyword_search(args.query, 5)
            display_keyword_search_results(args.query, results)

        case "build":
            print("Building inverted index...")
            build_command()
            print("Inverted index built successfully.")

        case "tf":
            print("Getting term frequency...")
            tf_command(int(args.doc_id), args.term) 

        case "idf":
            print("Inverse document frequency...")
            idf_command(args.term)

        case "tfidf":
            print("Inverse document frequency relevance...")
            tfidf_commmand(int(args.doc_id), args.term)

        case "bm25idf":
            print("bm25 Inverse document frequency...")
            bm25_idf_command(args.term)

        case "bm25tf":
            print("bm25 term frequency...")
            bm25_tf_command(args.doc_id, args.term, args.k1, args.b)

        case "bm25search":
            print("bm25 search...")
            bm25_search_command(args.query, args.limit)

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
