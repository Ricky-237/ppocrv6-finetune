import os
import json
import random
import cv2
import argparse
import numpy as np
from pathlib import Path

def process_paths(line):
    # Strip any hardcoded prefix like '/content/dataset/' and return a relative path.
    # The pseudo label format is typically:
    # /content/dataset/images/train/img1.jpg\t[{"transcription": "...", "points": ...}]
    
    parts = line.strip().split('\t')
    if len(parts) != 2:
        return None, None
    
    path_str, annot_str = parts
    
    # Extract the relative part after 'dataset/' or 'images/'
    # e.g. /content/dataset/images/train/img.jpg -> images/train/img.jpg
    path_obj = Path(path_str.replace('\\', '/'))
    
    # Find 'images' in parts
    try:
        idx = path_obj.parts.index('images')
        rel_path = Path(*path_obj.parts[idx:])
    except ValueError:
        # If 'images' not in path, just take the basename or last 3 parts as fallback
        rel_path = Path(*path_obj.parts[-3:])
        
    return str(rel_path).replace('\\', '/'), annot_str

def crop_image(img, points):
    points = np.array(points, dtype=np.float32)
    rect = cv2.boundingRect(points)
    x, y, w, h = rect
    crop = img[y:y+h, x:x+w].copy()
    
    points -= points.min(axis=0)
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [points.astype(np.int32)], (255, 255, 255))
    
    # Optional: apply mask to remove background
    res = cv2.bitwise_and(crop, crop, mask=mask)
    # Give it a white background instead of black
    bg = np.ones_like(crop, dtype=np.uint8) * 255
    cv2.bitwise_not(bg, bg, mask=mask)
    res = bg + res
    return res

def main():
    parser = argparse.ArgumentParser(description="Prepare PaddleOCR dataset from pseudo-labels")
    parser.add_argument('--count-lines', type=int, default=0, help='Number of lines to use from the dataset (0 for all)')
    args = parser.parse_args()

    base_dir = Path('./dataset')
    labels_file = base_dir / 'labels' / 'train_pseudo_labels.txt'
    
    if not labels_file.exists():
        print(f"Error: Could not find labels file at {labels_file}")
        return
        
    with open(labels_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    if args.count_lines > 0:
        lines = lines[:args.count_lines]
        print(f"Limiting dataset to {args.count_lines} lines...")
        
    # Process paths
    processed_data = []
    for line in lines:
        rel_path, annot = process_paths(line)
        if rel_path and annot:
            processed_data.append((rel_path, annot))
            
    # Shuffle for split
    random.seed(42)
    random.shuffle(processed_data)
    
    # 90/10 Split
    split_idx = int(len(processed_data) * 0.9)
    train_data = processed_data[:split_idx]
    eval_data = processed_data[split_idx:]
    
    print(f"Total samples: {len(processed_data)}")
    print(f"Train samples: {len(train_data)}")
    print(f"Eval samples:  {len(eval_data)}")
    
    # Detection sets
    with open(base_dir / 'det_train.txt', 'w', encoding='utf-8') as f:
        for p, a in train_data:
            f.write(f"{p}\t{a}\n")
            
    with open(base_dir / 'det_eval.txt', 'w', encoding='utf-8') as f:
        for p, a in eval_data:
            f.write(f"{p}\t{a}\n")
            
    # Recognition sets (crops)
    rec_train_dir = base_dir / 'rec_train_images'
    rec_eval_dir = base_dir / 'rec_eval_images'
    rec_train_dir.mkdir(parents=True, exist_ok=True)
    rec_eval_dir.mkdir(parents=True, exist_ok=True)
    
    def process_recognition(data, out_dir, out_file):
        count = 0
        with open(base_dir / out_file, 'w', encoding='utf-8') as f:
            for rel_path, annot_str in data:
                img_path = base_dir / rel_path
                if not img_path.exists():
                    continue
                    
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                    
                try:
                    annots = json.loads(annot_str)
                except json.JSONDecodeError:
                    continue
                    
                for idx, ann in enumerate(annots):
                    transcription = ann.get('transcription', '')
                    points = ann.get('points', [])
                    
                    if not transcription or not points:
                        continue
                        
                    crop = crop_image(img, points)
                    
                    # Save crop
                    crop_name = f"{Path(rel_path).stem}_crop_{idx}.jpg"
                    crop_path = out_dir / crop_name
                    cv2.imwrite(str(crop_path), crop)
                    
                    # Write to rec label file
                    # relative to base_dir
                    rel_crop_path = f"{out_dir.name}/{crop_name}"
                    f.write(f"{rel_crop_path}\t{transcription}\n")
                    count += 1
        return count
        
    print("Generating recognition training dataset...")
    train_rec_count = process_recognition(train_data, rec_train_dir, 'rec_train.txt')
    print("Generating recognition eval dataset...")
    eval_rec_count = process_recognition(eval_data, rec_eval_dir, 'rec_eval.txt')
    
    print(f"Recognition Train Crops: {train_rec_count}")
    print(f"Recognition Eval Crops:  {eval_rec_count}")
    print("Data preparation complete.")

if __name__ == '__main__':
    main()
