from pathlib import Path

# Dataset path
DATASET_PATH = Path("dataset/chest_xray_images")

splits = ["train", "test", "val"]

print("=" * 50)
print("Chest X-Ray Dataset Summary")
print("=" * 50)

total_images = 0

for split in splits:
    split_path = DATASET_PATH / split

    print(f"\n{split.upper()} SET")

    for class_name in ["NORMAL", "PNEUMONIA"]:
        class_path = split_path / class_name

        images = list(class_path.glob("*.jpeg"))
        count = len(images)

        total_images += count

        print(f"{class_name:<12}: {count} images")

print("\n" + "=" * 50)
print(f"Total Images: {total_images}")
print("=" * 50)