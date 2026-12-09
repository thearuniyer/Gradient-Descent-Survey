"""Download Fashion-MNIST and unpack the four IDX files into ./data

    python download_data.py
"""

import gzip
import shutil
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = [
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
]


def main(data_dir="data"):
    data_dir = Path(data_dir)
    data_dir.mkdir(exist_ok=True)
    for name in FILES:
        target = data_dir / name
        if target.exists():
            print(f"{name}: already there")
            continue
        print(f"{name}: downloading ...")
        archive_path = data_dir / (name + ".gz")
        urllib.request.urlretrieve(BASE_URL + name + ".gz", archive_path)
        with gzip.open(archive_path, "rb") as source, open(target, "wb") as destination:
            shutil.copyfileobj(source, destination)
        archive_path.unlink()
    print("Done.")


if __name__ == "__main__":
    main()
