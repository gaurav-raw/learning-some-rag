import argparse
from services.semenatic_search import verify_model, embed_text, verify_embeddings

def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify the model")    

    embed_parser = subparsers.add_parser("embed-text", help="Embed text")    
    embed_parser.add_argument("text", type=str, help="text to be embedded")

    verify_parser = subparsers.add_parser("verify-embeddings", help="verify embeddings")    

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            embed_text(args.text)
        case "verify-embeddings":
            verify_embeddings()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()