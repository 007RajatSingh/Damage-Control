import argparse
import json
import logging
from pathlib import Path
from typing import List

from semantic_search import Document, SemanticSearchPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Semantic Text Search over a directory of files.")
    parser.add_argument("--source", type=str, required=True, help="Directory containing text files (.txt, .md, .csv, .json, .log, .pdf, .docx, .html)")
    parser.add_argument("--query", type=str, required=True, help="Natural language search query")
    parser.add_argument("--doc-threshold", type=float, default=0.2, help="Stage 1: Document threshold (default: 0.2)")
    parser.add_argument("--sent-threshold", type=float, default=0.0, help="Stage 2: Sentence threshold (default: 0.0)")
    parser.add_argument("--report", type=str, default=None, help="Optional path to save a PDF report (e.g. search_report.pdf)")
    return parser.parse_args()

def load_documents(source_dir: Path) -> List[Document]:
    from semantic_search import DocumentScanner
    
    scanner = DocumentScanner(source_dir)
    docs = list(scanner.scan())
    return docs

def main():
    args = parse_args()
    source_path = Path(args.source).resolve()
    
    if not source_path.is_dir():
        logger.error(f"Source directory not found: {source_path}")
        return

    docs = load_documents(source_path)
    if not docs:
        logger.error(f"No valid text files found in {source_path}")
        return

    logger.info(f"Loaded {len(docs)} documents.")
    print(f"Query: {args.query}")
    print(f"Doc threshold (Stage 1): {args.doc_threshold}")
    print(f"Sentence threshold (Stage 2): {args.sent_threshold}")
    
    pipeline = SemanticSearchPipeline()
    results = pipeline.search(
        query=args.query,
        documents=docs,
        doc_threshold=args.doc_threshold,
        sentence_threshold=args.sent_threshold
    )
    
    from semantic_search import save_pdf_report
    
    if args.report and results:
        save_pdf_report(results, args.query, args.report)

    print("\n" + "=" * 60)
    print("SEARCH RESULTS")
    print("=" * 60)
    print(json.dumps(results, indent=4, ensure_ascii=False))
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
