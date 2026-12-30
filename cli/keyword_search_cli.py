import argparse
from services.keyword_search import search_command, build_command, tf_command, idf_command, bm25idf_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")

    subparsers.add_parser("build", help="Build the inverted index")
    
    tf_parser = subparsers.add_parser("tf", help="Build the term frequency")
    tf_parser.add_argument("doc_id", type=int, help="Search query")
    tf_parser.add_argument("term", type=str, help="Search query")

    idf_parser = subparsers.add_parser("idf", help = "get the idf for a term")
    idf_parser.add_argument("term", type=str, help="the query")

    tfidf_parser = subparsers.add_parser("tfidf", help = "get the tf-idf for a term")
    tfidf_parser.add_argument("doc_id", type=int, help="the query")

    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    args = parser.parse_args()

    match args.command:
        case "build":
            print("Building inverted index...")
            build_command()
            print("Inverted index built successfully.")
        case "search":
            print(f"searching for: {args.query}")
            results = search_command(args.query)
            for i, res in enumerate(results, 1):
                print(f"{i}. ({res['id']}) {res['title']}")
        case "tf":
            print(tf_command(args.doc_id, args.term))
        case "idf":
            print(f"{idf_command(args.term):.2f}")
        case "tfidf":
            tf_idf = tf_command(args.doc_id, args.term)*idf_command(args.term)
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")
        case "bm25idf":
            bm25idf = bm25idf_command(args.term)
            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")
        case _:
            parser.print_help()
            

if __name__ == "__main__":
    main()