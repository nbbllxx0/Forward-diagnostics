"""Unpack recorded multi-model episode JSON files from data/multi_model/episodes.tar.gz."""
from pathlib import Path
import tarfile

REPO = Path(__file__).resolve().parent.parent
ARCHIVE = REPO / "data" / "multi_model" / "episodes.tar.gz"
TARGET = REPO / "data" / "multi_model" / "runs"

def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE, "r:gz") as tf:
        tf.extractall(TARGET)
    count = sum(1 for _ in TARGET.rglob("*.json"))
    print(f"Unpacked {count} episode JSON files into {TARGET}")

if __name__ == "__main__":
    main()
