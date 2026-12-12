import argparse
from os import wait

from lib.chunked_semantic_search import embed_chunks, search_chunked
from lib.search_utils import CHUNK_LIMIT, CHUNK_OVERLAP, LIMIT, MAX_CHUNK_LIMIT
from lib.semantic_search import chunk_text, embed_query_text, embed_text, semantic_chunk_text, verify_embeddings, verify_model, semantic_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.add_parser("verify", help="Display model version")
    subparsers.add_parser("verify-embeddings", help="Displays embeddings")

    embed_parser = subparsers.add_parser("embed-text", help="Uses semantic model to embed text")
    embed_parser.add_argument("text", type=str, help="text to embed")

    embed_query = subparsers.add_parser("embed-query", help="Uses semantic model to embed user query")
    embed_query.add_argument("query", type=str, help="query to embed")

    semantic_search_parser = subparsers.add_parser("search", help="Search movies using full semantic Search")
    semantic_search_parser.add_argument("query", type=str, help="Search query")
    semantic_search_parser.add_argument("--limit", type=int, nargs="?", default=LIMIT, help="Result set limit")

    chunk_parser = subparsers.add_parser("chunk", help="Splits text into chunks of text")
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument("--chunk-size", type=int, nargs="?", default=CHUNK_LIMIT, help="Size of chunks")
    chunk_parser.add_argument("--overlap", type=int, nargs="?", default=CHUNK_OVERLAP, help="length of overlap")

    semantic_chunk = subparsers.add_parser("semantic-chunk", help="Splits text into chunks of text")
    semantic_chunk.add_argument("text", type=str, help="Text to chunk")
    semantic_chunk.add_argument("--max-chunk-size", type=int, nargs="?", default=MAX_CHUNK_LIMIT, help="Size of chunks")
    semantic_chunk.add_argument("--overlap", type=int, nargs="?", default=CHUNK_OVERLAP, help="length of overlap")

    subparsers.add_parser("embed-chunks", help="Uses semantic model to embed document chunks")

    search_chunded_parser = subparsers.add_parser("search-chunked", help="Search movies using full semantic Search")
    search_chunded_parser.add_argument("query", type=str, help="Search query")
    search_chunded_parser.add_argument("--limit", type=int, nargs="?", default=LIMIT, help="Result set limit")

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()

        case "verify-embeddings":
            verify_embeddings()

        case "embed-text":
            embed_text(args.text)

        case "embed-query":
            embed_query_text(args.query)

        case "search":
            semantic_search(args.query, args.limit)

        case "chunk":
            chunk_text(args.text, args.chunk_size, args.overlap)

        case "semantic-chunk":
            semantic_chunk_text(args.text, args.max_chunk_size, args.overlap) 

        case "embed-chunks":
            embed_chunks()

        case "search-chunked":
            search_chunked(args.query, args.limit)

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
