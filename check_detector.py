
from pathlib import Path

DATASET_PATH = Path("Dataset/chest_detector")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ["train", "test"]:
    print(f"\n{'=' * 40}")
    print(f"{split.upper()} DATASET")
    print("=" * 40)

    total = 0

    for category in ["chest", "non_chest"]:
        folder = DATASET_PATH / split / category

        if not folder.exists():
            print(f"{category}: FOLDER NOT FOUND")
            continue

        count = sum(
            1 for file in folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        total += count
        print(f"{category.upper():12}: {count:,} images")

    print(f"{'TOTAL':12}: {total:,} images")
