#!/usr/bin/env python3
"""
Swiggy RAG - Command Line Interface
Usage:
  python cli.py ingest --pdf ./data/swiggy_annual_report.pdf
  python cli.py query --question "What is Swiggy's revenue?"
  python cli.py interactive
"""

import argparse
import os
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║         🍕 Swiggy Annual Report RAG Assistant            ║
║         Ask questions about Swiggy's Annual Report       ║
╚══════════════════════════════════════════════════════════╝
""")


def print_response(response):
    print("\n" + "═" * 60)
    print(f"📌 QUERY: {response.query}")
    print("═" * 60)
    print(f"\n💬 ANSWER:\n{response.answer}")
    print(f"\n📊 Confidence: {response.confidence}")
    print(f"📄 Source Pages: {', '.join(map(str, response.source_pages))}")

    print("\n📚 RETRIEVED CONTEXTS:")
    for ctx in response.retrieved_contexts:
        print(f"\n  [{ctx.rank}] Page {ctx.chunk.page_number} | Section: {ctx.chunk.section}")
        print(f"      Similarity: {ctx.similarity_score:.4f}")
        preview = ctx.chunk.text[:200] + "..." if len(ctx.chunk.text) > 200 else ctx.chunk.text
        print(f"      Preview: {preview}")
    print("\n" + "═" * 60)


def cmd_ingest(args):
    from src.rag_engine import RAGPipeline
    pdf_path = args.pdf or os.environ.get("PDF_PATH", "./data/swiggy_annual_report.pdf")
    index_path = args.index_path or "./data/vector_store"

    if not Path(pdf_path).exists():
        print(f"❌ PDF not found: {pdf_path}")
        print("Download the Swiggy Annual Report and place it at the path above.")
        sys.exit(1)

    print(f"📂 Loading PDF: {pdf_path}")
    pipeline = RAGPipeline(pdf_path=pdf_path, index_path=index_path)
    pipeline.ingest()
    print(f"✅ Ingestion complete! {len(pipeline.chunks)} chunks indexed.")
    print(f"💾 Index saved to: {index_path}")


def cmd_query(args):
    from src.rag_engine import RAGPipeline
    index_path = args.index_path or "./data/vector_store"

    if not Path(f"{index_path}/index.faiss").exists():
        print("❌ No index found. Please run ingestion first:")
        print("   python cli.py ingest --pdf ./data/swiggy_annual_report.pdf")
        sys.exit(1)

    pipeline = RAGPipeline(index_path=index_path, top_k=args.top_k)
    pipeline.load_index()

    response = pipeline.query(args.question)

    if args.json:
        print(json.dumps({
            "query": response.query,
            "answer": response.answer,
            "confidence": response.confidence,
            "source_pages": response.source_pages
        }, indent=2))
    else:
        print_response(response)


def cmd_interactive(args):
    from src.rag_engine import RAGPipeline
    index_path = args.index_path or "./data/vector_store"

    if not Path(f"{index_path}/index.faiss").exists():
        print("❌ No index found. Please run: python cli.py ingest --pdf <path>")
        sys.exit(1)

    print_banner()
    print("Loading RAG pipeline...")
    pipeline = RAGPipeline(index_path=index_path, top_k=args.top_k)
    pipeline.load_index()
    print(f"✅ Ready! Loaded {len(pipeline.vector_store.chunks)} document chunks.\n")
    print("Type your question or 'quit' to exit.\n")

    while True:
        try:
            question = input("❓ Your question: ").strip()
            if question.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 👋")
                break
            if not question:
                continue

            print("\n🔍 Retrieving relevant context...")
            response = pipeline.query(question)
            print_response(response)

        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"❌ Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Swiggy Annual Report RAG System")
    parser.add_argument("--index-path", default="./data/vector_store", help="Vector store path")
    parser.add_argument("--top-k", type=int, default=5, help="Number of contexts to retrieve")

    subparsers = parser.add_subparsers(dest="command")

    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Process and index the PDF")
    ingest_parser.add_argument("--pdf", required=True, help="Path to Swiggy Annual Report PDF")

    # Query command
    query_parser = subparsers.add_parser("query", help="Ask a single question")
    query_parser.add_argument("--question", "-q", required=True, help="Question to ask")
    query_parser.add_argument("--json", action="store_true", help="Output as JSON")

    # Interactive mode
    subparsers.add_parser("interactive", help="Interactive Q&A session")

    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)
    elif args.command == "interactive":
        cmd_interactive(args)
    else:
        print_banner()
        parser.print_help()


if __name__ == "__main__":
    main()
