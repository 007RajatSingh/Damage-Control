#!/usr/bin/env python3
"""
Semantic Text Search Pipeline
=============================
A two-stage text retrieval script:
1. Retrieval (Bi-Encoder): Filters out irrelevant documents using efficient cosine similarity.
2. Extraction (Cross-Encoder): Chunks surviving documents into sentences and
   scores them precisely to extract the most relevant segments in chronological order.

Requires:
    pip install sentence-transformers nltk torch transformers
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass

# Suppress Hugging Face Hub HTTP requests by forcing offline mode once weights are cached
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path
from typing import Dict, Generator, List

import nltk
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

try:
    import PyPDF2
    HAS_PYPDF2 = True
except ImportError:
    HAS_PYPDF2 = False

try:
    import docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False

# ---------------------------------------------------------------------------
# Logging & Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Ensure the NLTK Punkt tokeniser is available
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    logger.info("Downloading NLTK 'punkt_tab' for sentence tokenisation...")
    nltk.download('punkt_tab', quiet=True)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
@dataclass
class Document:
    id: str
    text: str


# ═══════════════════════════════════════════════════════════════════════════
# Document Scanner — recursively reads text/markdown/pdf files
# ═══════════════════════════════════════════════════════════════════════════
class DocumentScanner:
    """Recursively finds text documents in *root_dir* and reads their content."""

    VALID_EXTENSIONS: set[str] = {".txt", ".md", ".csv", ".json", ".log"}
    if HAS_PYPDF2:
        VALID_EXTENSIONS.add(".pdf")
    if HAS_DOCX:
        VALID_EXTENSIONS.add(".docx")
    if HAS_BS4:
        VALID_EXTENSIONS.update([".html", ".htm"])

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Source directory not found: {self.root_dir}")

    def _extract_text_from_pdf(self, path: Path) -> str:
        if not HAS_PYPDF2:
            return ""
        text = []
        try:
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text.append(extracted)
        except Exception as e:
            logger.warning("Failed to read PDF %s: %s", path, e)
        return "\n".join(text)

    def _extract_text_from_docx(self, path: Path) -> str:
        if not HAS_DOCX:
            return ""
        try:
            doc = docx.Document(path)
            return "\n".join(paragraph.text for paragraph in doc.paragraphs)
        except Exception as e:
            logger.warning("Failed to read DOCX %s: %s", path, e)
            return ""
            
    def _extract_text_from_html(self, path: Path) -> str:
        if not HAS_BS4:
            return ""
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                soup = BeautifulSoup(f, "html.parser")
            return soup.get_text(separator="\n", strip=True)
        except Exception as e:
            logger.warning("Failed to read HTML %s: %s", path, e)
            return ""

    def scan(self) -> Generator[Document, None, None]:
        """Yield parsed Document objects containing file paths as IDs and their text content."""
        paths = [p for p in self.root_dir.rglob("*") if p.is_file() and p.suffix.lower() in self.VALID_EXTENSIONS]
        logger.info("Found %d supported document(s) in %s", len(paths), self.root_dir)

        for path in paths:
            try:
                ext = path.suffix.lower()
                text = ""
                
                if ext == ".pdf":
                    text = self._extract_text_from_pdf(path)
                elif ext == ".docx":
                    text = self._extract_text_from_docx(path)
                elif ext in [".html", ".htm"]:
                    text = self._extract_text_from_html(path)
                else:
                    # Attempt standard text decoding
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                
                if text.strip():
                    yield Document(id=str(path), text=text)

            except Exception as exc:
                logger.warning("Skipping %s — %s", path, exc)


# ═══════════════════════════════════════════════════════════════════════════
# Two-Stage Semantic Search Pipeline
# ═══════════════════════════════════════════════════════════════════════════
class SemanticSearchPipeline:
    def __init__(
        self,
        bi_encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cross_encoder_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
    ) -> None:
        """
        Initialise both embedding models.
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info("Using device: %s", self.device)

        logger.info("Loading Bi-Encoder (Retrieval Stage): %s", bi_encoder_name)
        self.bi_encoder = SentenceTransformer(bi_encoder_name, device=self.device)

        logger.info("Loading Cross-Encoder (Extraction Stage): %s", cross_encoder_name)
        self.cross_encoder = CrossEncoder(cross_encoder_name, device=self.device)

        logger.info("Models loaded successfully.")

    def search(
        self,
        query: str,
        documents: List[Document],
        doc_threshold: float = 0.2,
        sentence_threshold: float = 0.5,
    ) -> Dict[str, List[str]]:
        """
        Execute the two-stage search.
        
        Args:
            query: The natural language search string.
            documents: A list of Document objects to search through.
            doc_threshold: Minimum cosine similarity required to pass Stage 1.
            sentence_threshold: Minimum score required to pass Stage 2.
            
        Returns:
            A dictionary mapping Document ID -> List of matching sentences
            (in their original chronological order).
        """
        logger.info("Starting search. Query: '%s'", query)
        logger.info("Searching through %d document(s).", len(documents))

        if not documents:
            return {}

        results: Dict[str, List[str]] = {}

        # -------------------------------------------------------------------
        # Stage 1: Retrieval (Bi-Encoder)
        # Filter documents based on full-text similarity.
        # -------------------------------------------------------------------
        logger.info("--- Stage 1: Document Retrieval ---")
        
        # Encode the query
        query_emb = self.bi_encoder.encode(query, convert_to_tensor=True)
        
        # Encode all document texts
        doc_texts = [doc.text for doc in documents]
        doc_emb = self.bi_encoder.encode(doc_texts, convert_to_tensor=True)

        # Compute cosine similarity between query and all docs
        from sentence_transformers import util
        # util.cos_sim returns a matrix of shape (1, num_docs), handle device safely
        cos_scores = util.cos_sim(query_emb, doc_emb).squeeze(0).cpu().tolist()

        passed_docs: List[Document] = []
        for doc, score in zip(documents, cos_scores):
            if score >= doc_threshold:
                passed_docs.append(doc)
                logger.debug("Doc '%s' passed Stage 1 (score: %.4f)", doc.id, score)

        logger.info("Stage 1 complete: %d / %d documents passed threshold.", len(passed_docs), len(documents))

        # -------------------------------------------------------------------
        # Stage 2: Extraction (Cross-Encoder)
        # Sentence-level scoring for precise extraction.
        # -------------------------------------------------------------------
        if not passed_docs:
            return results

        logger.info("--- Stage 2: Sentence Extraction ---")
        
        for doc in passed_docs:
            # Chunk document into sentences (chronological order is innate here)
            sentences = nltk.sent_tokenize(doc.text)
            
            if not sentences:
                continue

            # Prepare inputs for the cross-encoder: List of [query, sentence]
            cross_inp = [[query, sentence] for sentence in sentences]
            
            # Get cross-encoder scores
            # Note: We must apply a Sigmoid activation because the model outputs raw logits (e.g., -10 to +10)
            cross_scores = self.cross_encoder.predict(cross_inp, activation_fn=torch.nn.Sigmoid()).tolist()

            matched_sentences: List[str] = []
            
            # Filter and collect sentences in their original order
            for sentence, score in zip(sentences, cross_scores):
                if score >= sentence_threshold:
                    matched_sentences.append(sentence)

            if matched_sentences:
                results[str(doc.id)] = matched_sentences
                logger.debug("Doc '%s' yielded %d matching sentence(s).", doc.id, len(matched_sentences))

        logger.info("Search complete. Match found in %d document(s).", len(results))
        return results


def save_pdf_report(results: Dict[str, List[str]], query: str, output_path: str) -> None:
    """Saves the search results as a formatted PDF report."""
    try:
        from fpdf import FPDF
        import textwrap
        
        raw_path = Path(output_path)
        out_dir = raw_path.parent / "semantic_search_results"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = (out_dir / raw_path.name).resolve()
        
        class ReportPDF(FPDF):
            def header(self):
                self.set_font("helvetica", "B", 16)
                self.cell(0, 10, "Semantic Search Report", new_x="LMARGIN", new_y="NEXT", align="C")
                self.ln(5)
                
            def footer(self):
                self.set_y(-15)
                self.set_font("helvetica", "I", 8)
                self.cell(0, 10, f"Page {self.page_no()}", new_x="LMARGIN", new_y="NEXT", align="C")

        pdf = ReportPDF()
        pdf.add_page()
        
        # Write Query and Summary
        pdf.set_font("helvetica", "B", 12)
        pdf.cell(0, 10, "Search Details:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("helvetica", "", 11)
        pdf.multi_cell(0, 8, f"Query: '{query}'", new_x="LMARGIN", new_y="NEXT")
        pdf.multi_cell(0, 8, f"Documents matched: {len(results)}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)
        
        pdf.set_draw_color(200, 200, 200)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(5)

        # Write Results
        for doc_id, sentences in results.items():
            pdf.set_font("helvetica", "B", 12)
            pdf.cell(0, 10, f"Document: {Path(doc_id).name}", new_x="LMARGIN", new_y="NEXT")
            
            pdf.set_font("helvetica", "I", 10)
            pdf.set_text_color(100, 100, 100)
            wrapped_source = "\n".join(textwrap.wrap(f"Source: {doc_id}", width=80))
            pdf.multi_cell(0, 6, wrapped_source, new_x="LMARGIN", new_y="NEXT")
            pdf.set_text_color(0, 0, 0)
            pdf.ln(3)
            
            pdf.set_font("helvetica", "", 11)
            for sentence in sentences:
                clean_sentence = sentence.replace('\n', ' ')
                wrapped_sentence = "\n".join(textwrap.wrap(f"- {clean_sentence}", width=85))
                pdf.multi_cell(0, 6, wrapped_sentence, new_x="LMARGIN", new_y="NEXT")
                pdf.ln(2)
            
            pdf.ln(5)
            pdf.line(10, pdf.get_y(), 200, pdf.get_y())
            pdf.ln(5)

        pdf.output(str(out_path))
        logger.info("Report successfully saved to %s", out_path)
    except ImportError:
        logger.error("fpdf2 is not installed. Please install it using 'pip install fpdf2'.")
    except Exception as e:
        logger.error("Failed to save PDF report to %s: %s", output_path, e)


# ═══════════════════════════════════════════════════════════════════════════
# CLI & GUI helpers
# ═══════════════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Semantic Text Search — find sentences in documents by natural-language query."
    )
    parser.add_argument("--source", type=str, default=None, help="Directory containing documents (.txt, .md, .pdf)")
    parser.add_argument("--query", type=str, default=None, help="Text query (e.g. 'information about artificial intelligence')")
    parser.add_argument(
        "--doc-threshold",
        type=float,
        default=0.2,
        help="Minimum bi-encoder similarity score for a document to pass Stage 1 (default: 0.2)",
    )
    parser.add_argument(
        "--sentence-threshold",
        type=float,
        default=0.5,
        help="Minimum cross-encoder similarity score for a sentence to be extracted in Stage 2 (default: 0.5)",
    )
    parser.add_argument("--report", type=str, default=None, help="Optional path to save a PDF report of the results (e.g. report.pdf)")
    return parser.parse_args()


def gui_select_directory(title: str = "Select folder") -> str | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        folder = filedialog.askdirectory(title=title)
        root.destroy()
        return folder if folder else None
    except Exception as exc:
        logger.error("GUI directory picker failed: %s", exc)
        return None


def prompt_query() -> str:
    query = input("Enter your search query: ").strip()
    if not query:
        logger.error("Empty query. Exiting.")
        sys.exit(1)
    return query


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main() -> None:
    args = parse_args()

    # --- Resolve source directory ---
    source = args.source
    if source is None:
        logger.info("No --source provided. Opening folder picker …")
        source = gui_select_directory("Select SOURCE document directory")
    if not source:
        logger.error("No source directory selected. Exiting.")
        sys.exit(1)

    # --- Resolve query ---
    query = args.query
    if query is None:
        query = prompt_query()

    source_path = Path(source).resolve()

    logger.info("Source:             %s", source_path)
    logger.info("Query:              %s", query)
    logger.info("Doc Threshold:      %.2f", args.doc_threshold)
    logger.info("Sentence Threshold: %.2f", args.sentence_threshold)

    # --- Read documents ---
    scanner = DocumentScanner(source_path)
    docs = list(scanner.scan())

    if not docs:
        logger.warning("No readable documents found in %s.", source_path)
        sys.exit(0)

    # --- Initialise pipeline ---
    pipeline = SemanticSearchPipeline()
    
    # --- Run search ---
    results = pipeline.search(
        query=query, 
        documents=docs, 
        doc_threshold=args.doc_threshold,
        sentence_threshold=args.sentence_threshold
    )

    # --- Output structured results ---
    print("\n" + "=" * 60)
    print(f"  SEARCH COMPLETE — Match found in {len(results)} document(s).")
    print("=" * 60)
    
    if results:
        print(json.dumps(results, indent=4, ensure_ascii=False))
        # Export report if requested
        if args.report:
            save_pdf_report(results, query, args.report)
    else:
        print("\nNo sentences met the similarity threshold.\n")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
