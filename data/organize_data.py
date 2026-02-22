import os
import shutil
from pathlib import Path

def organize_data():
    # Define recyclable items (based on common recycling guidelines)
    recyclable = ['glass', 'metal', 'paper', 'plastic']
    non_recyclable = ['cardboard', 'trash']  # We'll treat cardboard as non-recyclable for simplicity
    
    # Create organized structure
    base_dir = Path("dataset/organized")
    base_dir.mkdir(exist_ok=True)
    
    for category in ['recyclable', 'non_recyclable']:
        (base_dir / category).mkdir(exist_ok=True)
    
    source_dir = Path("dataset/dataset-resized")
    
    # Move images to appropriate folders
    for item in recyclable:
        src = source_dir / item
        if src.exists():
            dst = base_dir / "recyclable" / item
            shutil.copytree(src, dst, dirs_exist_ok=True)
    
    for item in non_recyclable:
        src = source_dir / item
        if src.exists():
            dst = base_dir / "non_recyclable" / item
            shutil.copytree(src, dst, dirs_exist_ok=True)
    
    print("Data organized successfully!")
    print(f"Recyclable images: {len(list((base_dir/'recyclable').rglob('*.jpg')))}")
    print(f"Non-recyclable images: {len(list((base_dir/'non_recyclable').rglob('*.jpg')))}")

if __name__ == "__main__":
    organize_data()