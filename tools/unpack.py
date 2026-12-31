"""Rebuild the two certificate files and print their content hashes."""

import hashlib
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = [
    ROOT.parent / "certificates" / "frozen_B5.packed.npz",
    ROOT.parent / "certificates" / "frozen_P3.packed.npz",
]


def content_hash(arrays):
    hashes = {
        key: hashlib.sha256(
            np.ascontiguousarray(arrays[key]).tobytes()
            + repr((arrays[key].dtype.str, arrays[key].shape)).encode()
        ).hexdigest()
        for key in sorted(arrays)
    }
    return hashlib.sha256("".join(key + value for key, value in hashes.items()).encode()).hexdigest()


def unpack(source):
    source = Path(source)
    name = source.name.removesuffix(".packed.npz")
    if name not in {"frozen_B5", "frozen_P3"}:
        raise ValueError(f"unexpected certificate filename: {source.name}")

    with np.load(source, allow_pickle=False) as archive:
        arrays = {}
        packed_names = set(archive.files)
        for raw_key in archive["order"]:
            key = str(raw_key)
            triangle_key = "T" + key
            if triangle_key in packed_names:
                triangle = archive[triangle_key]
                count = triangle.shape[-1]
                size = int(round((np.sqrt(8 * count + 1) - 1) / 2))
                if size * (size + 1) // 2 != count:
                    raise ValueError(f"invalid lower triangle for {key}")
                rows, cols = np.tril_indices(size)
                matrix = np.zeros((*triangle.shape[:-1], size, size), dtype=triangle.dtype)
                matrix[..., rows, cols] = triangle
                matrix[..., cols, rows] = triangle
                arrays[key] = matrix
            else:
                arrays[key] = archive["R" + key]

    target = ROOT / "cert" / (name + ".npz")
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    print(f"{target.name} content hash {content_hash(arrays)}")


if __name__ == "__main__":
    inputs = [Path(arg) for arg in sys.argv[1:]] or DEFAULT_INPUTS
    for source in inputs:
        unpack(source)
