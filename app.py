import os
import asyncio
from typing import AsyncGenerator
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import urllib.parse

app = FastAPI(title="Forensics Suite Tool")

# Path configs
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Create static directory if it doesn't exist
os.makedirs(STATIC_DIR, exist_ok=True)

# Mount static files (CSS/JS)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

templates = Jinja2Templates(directory=STATIC_DIR)

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serves the main frontend UI."""
    return templates.TemplateResponse("index.html", {"request": request})

async def run_process_and_stream(cmd: list) -> AsyncGenerator[str, None]:
    """
    Executes a shell command asynchronously and yields its stdout line-by-line 
    formatted for Server-Sent Events (SSE).
    """
    try:
        # Create asynchronous subprocess
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env
        )
        
        buffer = b''
        while True:
            chunk = await process.stdout.read(4096)
            if not chunk:
                if buffer:
                    text = buffer.decode('utf-8', errors='replace').strip()
                    if text:
                        yield f"data: {text}\n\n"
                break
            
            buffer += chunk
            while b'\n' in buffer or b'\r' in buffer:
                idx_n = buffer.find(b'\n')
                idx_r = buffer.find(b'\r')
                
                idxs = [i for i in (idx_n, idx_r) if i != -1]
                idx = min(idxs)
                
                line = buffer[:idx]
                buffer = buffer[idx+1:]
                
                text = line.decode('utf-8', errors='replace').strip()
                if text:
                    yield f"data: {text}\n\n"
                
        await process.wait()
        
        if process.returncode == 0:
            yield f"data: [DONE] Process completed successfully.\n\n"
        else:
            yield f"data: [ERROR] Process exited with code {process.returncode}.\n\n"
            
    except Exception as e:
        yield f"data: [CRITICAL ERROR] Failed to run process: {str(e)}\n\n"

@app.get("/api/select_directory")
async def api_select_directory(title: str = "Select Directory"):
    """
    Opens a native OS folder picker dialog on the host machine and returns the selected path.
    (This is necessary because modern web browsers cannot read absolute local paths for security reasons).
    """
    try:
        import subprocess
        
        # 1. Try Zenity (Linux Native GNOME/KDE file picker)
        try:
            result = subprocess.run(['zenity', '--file-selection', '--directory', '--title', title], 
                                    capture_output=True, text=True, check=True)
            folder_path = result.stdout.strip()
            if folder_path:
                return {"path": folder_path}
            else:
                return {"error": "Selection cancelled"}
                
        except subprocess.CalledProcessError as e:
            # Zenity returns exit code 1 when the user clicks 'Cancel' or closes the window
            if e.returncode == 1 or e.returncode == 5:
                return {"error": "Selection cancelled"}
            # If it's another error, we can attempt the tkinter fallback
            pass
        except FileNotFoundError:
            # Zenity is not installed on this machine
            pass
            
        # 2. Fallback to Tkinter (Windows/Mac/Linux with python3-tk)
        try:
            import tkinter as tk
            from tkinter import filedialog
            
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True) # Bring to front
            
            folder_path = filedialog.askdirectory(title=title, parent=root)
            root.destroy()
            
            if folder_path:
                return {"path": folder_path}
            else:
                return {"error": "Selection cancelled"}
        except ImportError:
            return {"error": "Tkinter not installed, and zenity failed. Please type paths manually."}
            
    except Exception as e:
        return {"error": str(e)}

@app.get("/api/search/text")
async def api_search_text(source: str, query: str, doc_threshold: float = 0.1, sent_threshold: float = 0.0, report: str = "search_report.pdf"):
    """Wrapper for Semantic Text Search."""
    decoded_source = urllib.parse.unquote(source)
    cmd = [
        "python", "semantic_search_cli.py",
        "--source", decoded_source,
        "--query", query,
        "--doc-threshold", str(doc_threshold),
        "--sent-threshold", str(sent_threshold),
        "--report", report
    ]
    return StreamingResponse(run_process_and_stream(cmd), media_type="text/event-stream")

@app.get("/api/search/image")
async def api_search_image(source: str, dest: str, query: str, threshold: float = 0.25):
    """Wrapper for CLIP Image Search."""
    decoded_source = urllib.parse.unquote(source)
    decoded_dest = urllib.parse.unquote(dest)
    cmd = [
        "python", "clip_search.py",
        "--source", decoded_source,
        "--dest", decoded_dest,
        "--query", query,
        "--threshold", str(threshold)
    ]
    return StreamingResponse(run_process_and_stream(cmd), media_type="text/event-stream")

@app.get("/api/detect/deepfake")
async def api_detect_deepfake(source: str, dest: str, fps: int = 2, threshold: float = 0.6):
    """Wrapper for Deepfake Detection pipeline."""
    decoded_source = urllib.parse.unquote(source)
    decoded_dest = urllib.parse.unquote(dest)
    cmd = [
        "python", "deepfake_detect.py",
        "--source", decoded_source,
        "--dest", decoded_dest,
        "--fps", str(fps),
        "--threshold", str(threshold)
    ]
    return StreamingResponse(run_process_and_stream(cmd), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    # Start the local development server
    uvicorn.run(app, host="0.0.0.0", port=8000)
