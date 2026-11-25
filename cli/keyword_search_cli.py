import argparse

from keyword_search import build_command, display_keyword_search_results, idf_command, keyword_search, tf_command, tfidf_commmand 


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    search_parser = subparsers.add_parser("build", help="build movie cache")

    search_parser = subparsers.add_parser("tf", help="Lookup term frequency")
    search_parser.add_argument("doc_id", type=str, help="Document to loopup")
    search_parser.add_argument("term", type=str, help="term to loopup")

    search_parser = subparsers.add_parser("idf", help="Inverse document frequency")
    search_parser.add_argument("term", type=str, help="term to loopup")


    search_parser = subparsers.add_parser("tfidf", help="Lookup term frequency relevance")
    search_parser.add_argument("doc_id", type=str, help="Document to loopup")
    search_parser.add_argument("term", type=str, help="term to loopup")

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

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
