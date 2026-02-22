# Damage Control Forensics Suite

The Damage Control Forensics Suite provides a unified web dashboard and CLI tools for semantic text search, CLIP image search, and deepfake detection.

## Web Dashboard (Recommended)

To run the full suite with the interactive web interface:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the FastAPI server
python app.py
```
Open `http://localhost:8000` in your web browser to access the unified dashboard. The UI directly streams the execution logs from the backend AI pipelines so you can monitor progress in real-time.

---

## CLIP Semantic Image Search

Find images in any local folder (or mounted USB drive) by describing what you're looking for in plain English. Powered by [OpenAI CLIP](https://openai.com/research/clip).

## Quick Start

```bash
# 1. Install dependencies (preferably inside a virtual environment)
pip install -r requirements.txt

# 2. Run a search
python clip_search.py \
    --source /path/to/your/images \
    --dest   /path/to/output \
    --query  "a dog playing in the grass"
```

If you omit `--source` or `--dest`, a GUI folder picker will open automatically.
If you omit `--query`, you'll be prompted interactively.

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | *(GUI picker)* | Directory to scan for images |
| `--dest` | *(GUI picker)* | Where to place the results folder |
| `--query` | *(interactive)* | Natural-language search query |
| `--threshold` | `0.25` | Minimum cosine-similarity score |
| `--top-k` | *all* | Keep only the top K matches |
| `--batch-size` | `32` | Images processed per batch (tune for RAM/VRAM) |

## How It Works

1. **CLIP model** is loaded once (auto-detects CUDA GPU → falls back to CPU).
2. The source folder is **recursively scanned** for `.jpg`, `.jpeg`, `.png`, `.webp` files.
3. Images are processed in **batches** to avoid memory overflow.
4. **Cosine similarity** is computed between the text query embedding and every image embedding.
5. Images above the similarity threshold are **copied** into `results_<query>/` inside the destination directory.

## Supported Image Formats

JPG · JPEG · PNG · WEBP

## Notes

- **First run** will download the CLIP model weights (~600 MB). Subsequent runs use the local cache.
- **tkinter** is part of Python's standard library but may need separate installation on some Linux distros: `sudo apt install python3-tk`.
- Corrupted or unreadable images are automatically skipped with a warning.

## Text Search

A two-stage semantic text pipeline (`semantic_search.py`) has also been added. It uses `sentence-transformers` and `nltk` to extract the exact sentences matching a natural language query in their original, chronological order.

Run the example to see it in action:
```bash
python semantic_search.py
```

Alternatively, you can search across an entire directory of text files (.txt, .md, .json, .csv, .docx, .html) using the CLI wrapper:
```bash
python semantic_search_cli.py \
    --source /path/to/txt/files \
    --query "search for all documents where there is some information about killing someone" \
    --report doc_search_report.pdf
```

## Deepfake Detection

A robust deepfake detection pipeline (`deepfake_detect.py`) has been added. It utilizes **MTCNN** for face extraction and a pre-trained **XceptionNet** binary classifier (trained on FaceForensics++) to identify forged media.

### Features
- **Images & Videos**: Processes both formats, sampling videos at a configurable FPS and aggregating decisions via majority voting.
- **Auto-Download**: Automatically downloads a custom FaceForge Xception checkpoint securely from HuggingFace (`detector_best.pth`) on its first run if one is not present.
- **Reporting**: Copies flagged media into a `detected_fakes_<timestamp>` directory and generates a detailed CSV analysis report.

### Quick Start

1. Install the specialized ML dependencies:
```bash
pip install -r requirements.txt
```

2. Run the detection script:
```bash
python deepfake_detect.py \
    --source /path/to/suspicious/media \
    --dest /path/to/output_reports \
    --fps 2 \
    --threshold 0.6 \
    --batch-size 16
```

*(Note: If you omit `--source` or `--dest`, a GUI folder picker will automatically prompt you to select them.)*

### Manual Weights
If the automatic weights download fails, you can manually download the HuggingFace weights from `https://huggingface.co/huzaifanasirrr/faceforge-detector/resolve/main/detector_best.pth` and place the file in the project's root folder as `xception_ffplus.pth`.
