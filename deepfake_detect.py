import os
import sys
import time
import shutil
import argparse
import csv
import urllib.request
from datetime import datetime
from pathlib import Path

import cv2
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm

try:
    from facenet_pytorch import MTCNN
    import timm
except ImportError:
    print("Error: Missing required packages.")
    print("Please install them using:")
    print("pip install torch torchvision timm facenet-pytorch opencv-python-headless Pillow tqdm")
    sys.exit(1)

# We use the robust FaceForge detector checkpoint from HuggingFace
FFPLUS_WEIGHTS_URL = "https://huggingface.co/huzaifanasirrr/faceforge-detector/resolve/main/detector_best.pth"
WEIGHTS_FILENAME = "detector_best.pth"

def download_weights(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading pre-trained FaceForensics++ XceptionNet weights to {filename}...")
        try:
            with tqdm(unit='B', unit_scale=True, unit_divisor=1024, miniters=1, desc="Downloading Weights") as t:
                def reporthook(blocknum, blocksize, totalsize):
                    t.total = totalsize
                    t.update(blocknum * blocksize - t.n)
                urllib.request.urlretrieve(url, filename, reporthook=reporthook)
            print("Download complete.")
        except Exception as e:
            print(f"Failed to download weights: {e}")
            print(f"Please manually download them and place them in the project directory as '{filename}'.")
            sys.exit(1)

class FaceForgeDetector(nn.Module):
    def __init__(self):
        super(FaceForgeDetector, self).__init__()
        # legacy_xception naturally outputs 2048 features when global_pool='avg'
        self.xception = timm.create_model('legacy_xception', pretrained=False, num_classes=0, global_pool='avg')
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 2)
        )
        
    def forward(self, x):
        features = self.xception(x)
        return self.classifier(features)

def build_model(device):
    """
    Builds the FaceForgeDetector and loads the pre-trained weights.
    """
    download_weights(FFPLUS_WEIGHTS_URL, WEIGHTS_FILENAME)
    
    model = FaceForgeDetector()
    
    try:
        state = torch.load(WEIGHTS_FILENAME, map_location=device)
        state_dict = state.get('model_state_dict', state)
        
        # Handle cases where model checkpoint keys might have 'module.' prefix
        if list(state_dict.keys())[0].startswith('module.'):
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            
        model.load_state_dict(state_dict, strict=True)
    except Exception as e:
        print(f"Error loading model weights from {WEIGHTS_FILENAME}: {e}")
        print("The file might be corrupted or incomplete. Please delete it and run the script again to re-download.")
        sys.exit(1)
        
    model.to(device)
    model.eval()
    return model

def get_device():
    if torch.cuda.is_available():
        print("Hardware detected: CUDA (GPU acceleration enabled).")
        return torch.device("cuda")
    else:
        print("Hardware detected: CPU. Inference may be slow.")
        return torch.device("cpu")

def prompt_directory(title):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        folder_path = filedialog.askdirectory(title=title)
        if not folder_path:
            print("Directory selection cancelled.")
            sys.exit(0)
        return folder_path
    except ImportError:
        print("tkinter is not available for GUI selection.")
        print("Please provide the directories via command line arguments (--source and --dest).")
        sys.exit(1)

def extract_faces_from_image(img_path, mtcnn):
    try:
        img = Image.open(img_path).convert('RGB')
        # MTCNN returns a list of faces if keep_all=True
        faces = mtcnn(img)
        if faces is None:
            return []
        # Normal MTCNN returns a single tensor if keep_all=False. 
        # Make it a list to generalize.
        if isinstance(faces, torch.Tensor):
            if faces.ndim == 3:
                faces = [faces]
            elif faces.ndim == 4:
                faces = list(faces)
        return faces
    except Exception as e:
        print(f"Error extracting face from image {img_path}: {e}")
        return []

def extract_faces_from_video(video_path, mtcnn, fps_sample=1):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error opening video file {video_path}")
        return []

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    if original_fps <= 0:
        original_fps = 30 # fallback
        
    frame_interval = int(original_fps / fps_sample)
    if frame_interval < 1:
        frame_interval = 1

    faces = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % frame_interval == 0:
            # Convert BGR to RGB for MTCNN/PIL
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            
            try:
                face = mtcnn(pil_img)
                if face is not None:
                    # If keep_all=False, face is a 3D tensor [C, H, W]
                    faces.append(face)
            except Exception:
                pass
                
        frame_count += 1

    cap.release()
    return faces

def process_media(source_dir, dest_dir, batch_size, fps_sample, threshold):
    device = get_device()
    
    # 1. Initialize Face Detector (MTCNN)
    # image_size=299 aligns with Xception's expected input
    print("Loading MTCNN Face Detector...")
    mtcnn = MTCNN(keep_all=False, image_size=299, margin=40, device=device)
    
    # 2. Initialize XceptionNet
    print("Loading XceptionNet model...")
    model = build_model(device)
    
    # 3. Prepare the Output Directory & Report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fakes_dir = Path(dest_dir) / f"detected_fakes_{timestamp}"
    fakes_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = Path(dest_dir) / f"deepfake_report_{timestamp}.csv"
    
    media_extensions = {'.jpg', '.jpeg', '.png', '.mp4', '.avi', '.mov', '.mkv'}
    files_to_scan = []
    for root, _, files in os.walk(source_dir):
        for file in files:
            if Path(file).suffix.lower() in media_extensions:
                files_to_scan.append(Path(root) / file)
                
    if not files_to_scan:
        print(f"No valid media files found in {source_dir}.")
        return

    print(f"Found {len(files_to_scan)} media files. Beginning scan...")
    
    flagged_items = []
    
    with torch.no_grad():
        for file_path in tqdm(files_to_scan, desc="Scanning Media"):
            ext = file_path.suffix.lower()
            faces = []
            
            # Extract faces based on media type
            if ext in {'.mp4', '.avi', '.mov', '.mkv'}:
                faces = extract_faces_from_video(file_path, mtcnn, fps_sample)
            else:
                faces = extract_faces_from_image(file_path, mtcnn)
                
            if not faces:
                continue # Skip if no faces detected
                
            # Batch process the faces
            face_tensor = torch.stack(faces).to(device)
            # Normalize to XceptionNet range [-1, 1], MTCNN outputs [-1, 1] natively so it's ready.
            
            dataset_size = len(face_tensor)
            fake_votes = 0
            total_votes = 0
            
            for i in range(0, dataset_size, batch_size):
                batch = face_tensor[i:i+batch_size]
                outputs = model(batch)
                
                # Apply softmax to get probabilities
                probs = nn.functional.softmax(outputs, dim=1)
                
                # Assuming index 1 corresponds to "Fake" in FaceForensics binary mapping
                fake_probs = probs[:, 1].cpu().numpy()
                
                for prob in fake_probs:
                    total_votes += 1
                    if prob >= threshold:
                        fake_votes += 1
            
            # Majority voting
            if total_votes > 0:
                fake_ratio = fake_votes / total_votes
                if fake_ratio >= 0.5: # 50% or more frames classified as fake
                    flagged_items.append({
                        'filename': file_path.name,
                        'original_path': str(file_path),
                        'confidence_score': round(float(fake_ratio), 4)
                    })
                    
                    # Copy to fakes directory
                    try:
                        shutil.copy2(file_path, fakes_dir / file_path.name)
                    except Exception as e:
                        print(f"Failed to copy {file_path.name}: {e}")

    # Generate CSV Report
    print(f"\nScan complete. Total fakes detected: {len(flagged_items)}")
    
    with open(report_path, mode='w', newline='', encoding='utf-8') as csv_file:
        fieldnames = ['filename', 'original_path', 'confidence_score']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        
        writer.writeheader()
        for item in flagged_items:
            writer.writerow(item)
            
    print(f"Detailed report saved to {report_path}")
    print(f"Flagged files copied to {fakes_dir}")

def main():
    parser = argparse.ArgumentParser(description="Deepfake Detection Pipeline using XceptionNet and MTCNN.")
    parser.add_argument("--source", type=str, help="Source directory containing media files to scan.")
    parser.add_argument("--dest", type=str, help="Destination directory to save reports and flagged media.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for model inference (default: 16).")
    parser.add_argument("--fps", type=int, default=2, help="Frames per second to sample from videos (default: 2).")
    parser.add_argument("--threshold", type=float, default=0.6, help="Confidence threshold for classifying a face as Fake (default: 0.6).")
    
    args = parser.parse_args()
    
    source_dir = args.source
    dest_dir = args.dest
    
    if not source_dir:
        print("No source directory provided. Opening GUI picker...")
        source_dir = prompt_directory("Select Source Directory (Media to Scan)")
        
    if not dest_dir:
        print("No destination directory provided. Opening GUI picker...")
        dest_dir = prompt_directory("Select Destination Directory (For Reports & Fakes)")
        
    if not os.path.exists(source_dir):
        print(f"Error: Source directory {source_dir} does not exist.")
        sys.exit(1)
        
    if not os.path.exists(dest_dir):
        print(f"Error: Destination directory {dest_dir} does not exist.")
        sys.exit(1)
        
    process_media(source_dir, dest_dir, args.batch_size, args.fps, args.threshold)

if __name__ == "__main__":
    main()
