
from pathlib import Path

# Dataset folder
dataset_path = Path("dataset")

# Supported image formats
extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if not dataset_path.exists():
    print("ERROR: dataset folder not found!")
else:
    total = 0

    for folder in sorted(dataset_path.iterdir()):
        if folder.is_dir():
            images = [
                file for file in folder.iterdir()
                if file.is_file() and file.suffix.lower() in extensions
            ]

            count = len(images)
            total += count

            print(f"{folder.name}: {count} images")

    print("-" * 35)
    print(f"TOTAL: {total} images")
