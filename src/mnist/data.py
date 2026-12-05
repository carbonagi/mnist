import gzip
import struct
from pathlib import Path

import numpy as np


def load_images(path: str | Path):
    with gzip.open(path, "rb") as f:
        header = f.read(16)
        magic, num, rows, cols = struct.unpack(">IIII", header)
        assert magic == 2051, (
            f"Invalid magic number {magic} in MNIST image file: {path}"
        )

        data = np.frombuffer(f.read(), dtype=np.uint8)
        data = data.reshape(num, rows, cols)
    return data


def load_labels(path: str | Path):
    with gzip.open(path, "rb") as f:
        header = f.read(8)
        magic, _num = struct.unpack(">II", header)
        assert magic == 2049, (
            f"Invalid magic number {magic} in MNIST label file: {path}"
        )

        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data


def one_hot(label, num_classes=10):
    vec = np.zeros((num_classes, 1))
    vec[label] = 1.0
    return vec
