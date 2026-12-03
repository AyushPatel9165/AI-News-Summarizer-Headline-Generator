from datasets import load_dataset
from pathlib import Path

def main():
    output_dir = Path("dataset/cnn_dailymail_full")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading FULL CNN/DailyMail dataset...")

    dataset = load_dataset(
        "abisee/cnn_dailymail",
        "3.0.0"
    )

    print("\nSplit-wise records:")
    for split, data in dataset.items():
        print(f"{split}: {len(data):,}")

    total = sum(len(data) for data in dataset.values())

    print(f"\nTotal records: {total:,}")

    if total != 311971:
        raise ValueError(
            f"Expected 311971 records, received {total}"
        )

    print("\nSaving complete dataset...")
    dataset.save_to_disk(str(output_dir))

    print("\nDOWNLOAD SUCCESSFUL!")
    print("Total records:", total)
    print("Location:", output_dir.resolve())

if __name__ == "__main__":
    main()
