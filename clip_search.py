#!/usr/bin/env python3
"""
CLIP Semantic Image Search
==========================
Uses OpenAI's CLIP model (via Hugging Face transformers) to find images in a
local directory that semantically match a free-form text query.

Matching images are copied into a results sub-folder inside the chosen
destination directory.

Usage:
    python clip_search.py --source /path/to/images --dest /path/to/output \
                          --query "a dog playing in the grass"

If CLI arguments are omitted the script falls back to a tkinter folder picker.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Generator

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Supported image extensions (lowercased, with dot)
# ---------------------------------------------------------------------------
VALID_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp"}


# ═══════════════════════════════════════════════════════════════════════════
# Image Scanner — recursively discovers image files and yields them in batches
# ═══════════════════════════════════════════════════════════════════════════
class ImageScanner:
    """Recursively finds images in *root_dir* and yields them in batches."""

    def __init__(self, root_dir: str | Path, batch_size: int = 32) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.batch_size = batch_size

        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Source directory not found: {self.root_dir}")

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _is_image(path: Path) -> bool:
        return path.suffix.lower() in VALID_EXTENSIONS

    def _collect_paths(self) -> list[Path]:
        """Return a sorted list of all image paths under the root."""
        return sorted(p for p in self.root_dir.rglob("*") if p.is_file() and self._is_image(p))

    # -- public API --------------------------------------------------------
    def scan(self) -> Generator[list[Path], None, None]:
        """Yield successive batches of image paths."""
        paths = self._collect_paths()
        logger.info("Found %d image(s) in %s", len(paths), self.root_dir)

        for start in range(0, len(paths), self.batch_size):
            yield paths[start : start + self.batch_size]

    def total(self) -> int:
        """Total number of images (used for progress bars)."""
        return len(self._collect_paths())


# ═══════════════════════════════════════════════════════════════════════════
# CLIP Search Engine — handles model loading, embedding & similarity
# ═══════════════════════════════════════════════════════════════════════════
class CLIPSearchEngine:
    """Wraps the CLIP model for text-to-image semantic search."""

    MODEL_NAME = "openai/clip-vit-base-patch32"

    def __init__(self, device: str | None = None) -> None:
        # Auto-detect GPU / CPU
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info("Using device: %s", self.device)
        logger.info("Loading CLIP model: %s …", self.MODEL_NAME)

        self.model: CLIPModel = CLIPModel.from_pretrained(self.MODEL_NAME).to(self.device)
        self.processor: CLIPProcessor = CLIPProcessor.from_pretrained(self.MODEL_NAME)

        # Put model in eval mode — we only do inference
        self.model.eval()
        logger.info("Model loaded successfully.")

    # -----------------------------------------------------------------
    # Embedding helpers
    # -----------------------------------------------------------------
    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        """
        Encode a text query into a normalised embedding vector.

        Steps:
          1. Tokenise the query via CLIPProcessor.
          2. Pass tokens through the text encoder of CLIP.
          3. L2-normalise the resulting vector so that dot-product == cosine sim.
        """
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        text_features_output = self.model.get_text_features(**inputs)
        # Extract the actual tensor and L2-normalise
        text_features = F.normalize(text_features_output.pooler_output, p=2, dim=-1)
        return text_features  # shape: (1, embed_dim)

    @torch.no_grad()
    def encode_images(self, image_paths: list[Path]) -> tuple[torch.Tensor, list[Path]]:
        """
        Encode a batch of images into normalised embedding vectors.

        Corrupted or unreadable files are silently skipped and logged.

        Returns:
            (embeddings, valid_paths) — only images that loaded successfully.
        """
        images: list[Image.Image] = []
        valid_paths: list[Path] = []

        for path in image_paths:
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
                valid_paths.append(path)
            except Exception as exc:
                logger.warning("Skipping %s — %s", path, exc)

        if not images:
            return torch.empty(0), []

        # Preprocess images and move tensors to the compute device
        inputs = self.processor(images=images, return_tensors="pt", padding=True).to(self.device)
        image_features_output = self.model.get_image_features(**inputs)
        # L2-normalise for cosine similarity
        image_features = F.normalize(image_features_output.pooler_output, p=2, dim=-1)
        return image_features, valid_paths

    # -----------------------------------------------------------------
    # Similarity
    # -----------------------------------------------------------------
    @staticmethod
    def cosine_similarity(text_emb: torch.Tensor, image_embs: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine similarity between one text embedding and N image
        embeddings.  Both inputs are assumed to be L2-normalised, so
        cosine similarity reduces to a simple matrix multiply.

        Returns:
            1-D tensor of shape (N,) with similarity scores in [-1, 1].
        """
        # text_emb: (1, D)   image_embs: (N, D) → result: (N,)
        return (image_embs @ text_emb.T).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════
# Search orchestration
# ═══════════════════════════════════════════════════════════════════════════
def search(
    engine: CLIPSearchEngine,
    scanner: ImageScanner,
    query: str,
    dest_dir: Path,
    threshold: float = 0.25,
    top_k: int | None = None,
) -> list[tuple[Path, float]]:
    """
    Run the full search pipeline:
      1. Encode the text query once.
      2. Stream image batches, encode each batch, compute similarity.
      3. Collect all (path, score) pairs that pass the threshold.
      4. Optionally keep only top-K results.
      5. Copy matching images to the destination folder.
    """
    # --- 1. Text embedding (computed once) ---
    text_emb = engine.encode_text(query)

    # --- 2–3. Process image batches and collect results ---
    results: list[tuple[Path, float]] = []
    total_images = scanner.total()

    with tqdm(total=total_images, desc="Scanning images", unit="img") as pbar:
        for batch_paths in scanner.scan():
            image_embs, valid_paths = engine.encode_images(batch_paths)

            if len(valid_paths) == 0:
                pbar.update(len(batch_paths))
                continue

            scores = engine.cosine_similarity(text_emb, image_embs)

            for path, score in zip(valid_paths, scores.cpu().tolist()):
                if score >= threshold:
                    results.append((path, score))

            pbar.update(len(batch_paths))

    # --- 4. Top-K filtering ---
    results.sort(key=lambda x: x[1], reverse=True)
    if top_k is not None and len(results) > top_k:
        results = results[:top_k]

    # --- 5. Copy matching images ---
    if results:
        # Sanitise the query to make a folder-safe name
        safe_query = re.sub(r"[^\w\s-]", "", query).strip().replace(" ", "_")
        results_folder = dest_dir / f"results_{safe_query}"
        results_folder.mkdir(parents=True, exist_ok=True)

        logger.info("Copying %d matching image(s) to %s", len(results), results_folder)
        for path, score in results:
            dest_path = results_folder / path.name
            # Handle filename collisions by appending the score
            if dest_path.exists():
                stem = dest_path.stem
                dest_path = results_folder / f"{stem}_{score:.4f}{dest_path.suffix}"
            shutil.copy2(path, dest_path)
            logger.info("  %.4f  %s", score, path.name)
    else:
        logger.info("No images matched the query above the threshold (%.2f).", threshold)

    return results


# ═══════════════════════════════════════════════════════════════════════════
# CLI & GUI helpers
# ═══════════════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CLIP Semantic Image Search — find images by natural-language query."
    )
    parser.add_argument("--source", type=str, default=None, help="Source directory containing images")
    parser.add_argument("--dest", type=str, default=None, help="Destination directory for results")
    parser.add_argument("--query", type=str, default=None, help="Text query (e.g. 'a cat sitting on a couch')")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Minimum cosine-similarity score to consider a match (default: 0.25)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Return only the top K results (default: return all above threshold)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of images to process per batch (default: 32)",
    )
    return parser.parse_args()


def gui_select_directory(title: str = "Select folder") -> str | None:
    """Open a tkinter folder picker and return the selected path."""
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
    """Prompt the user for a text query interactively."""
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
        source = gui_select_directory("Select SOURCE image directory")
    if not source:
        logger.error("No source directory selected. Exiting.")
        sys.exit(1)

    # --- Resolve destination directory ---
    dest = args.dest
    if dest is None:
        logger.info("No --dest provided. Opening folder picker …")
        dest = gui_select_directory("Select DESTINATION directory for results")
    if not dest:
        logger.error("No destination directory selected. Exiting.")
        sys.exit(1)

    # --- Resolve query ---
    query = args.query
    if query is None:
        query = prompt_query()

    source_path = Path(source).resolve()
    dest_path = Path(dest).resolve()
    dest_path.mkdir(parents=True, exist_ok=True)

    logger.info("Source:      %s", source_path)
    logger.info("Destination: %s", dest_path)
    logger.info("Query:       %s", query)
    logger.info("Threshold:   %.2f", args.threshold)
    logger.info("Top-K:       %s", args.top_k or "all")
    logger.info("Batch size:  %d", args.batch_size)

    # --- Initialise components ---
    engine = CLIPSearchEngine()
    scanner = ImageScanner(source_path, batch_size=args.batch_size)

    # --- Run search ---
    results = search(
        engine=engine,
        scanner=scanner,
        query=query,
        dest_dir=dest_path,
        threshold=args.threshold,
        top_k=args.top_k,
    )

    # --- Summary ---
    print("\n" + "=" * 60)
    print(f"  Search complete — {len(results)} image(s) matched.")
    if results:
        safe_query = re.sub(r"[^\w\s-]", "", query).strip().replace(" ", "_")
        print(f"  Results saved to: {dest_path / f'results_{safe_query}'}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
