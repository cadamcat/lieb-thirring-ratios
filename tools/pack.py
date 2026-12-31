"""Pack a certificate, storing bitwise-symmetric matrices by lower triangle."""

import hashlib
import sys
from pathlib import Path

import numpy as np


def content_hash(arrays):
    hashes = {
        key: hashlib.sha256(
            np.ascontiguousarray(arrays[key]).tobytes()
            + repr((arrays[key].dtype.str, arrays[key].shape)).encode()
        ).hexdigest()
        for key in sorted(arrays)
    }
    return hashlib.sha256("".join(key + value for key, value in hashes.items()).encode()).hexdigest()


def pack(source, destination):
    with np.load(source, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}

    packed = {}
    for key, value in arrays.items():
        if value.ndim >= 2 and value.shape[-1] == value.shape[-2]:
            mirror = np.swapaxes(value, -1, -2)
            left = np.ascontiguousarray(value).view(np.uint8).reshape(-1)
            right = np.ascontiguousarray(mirror).view(np.uint8).reshape(-1)
            if np.array_equal(left, right):
                rows, cols = np.tril_indices(value.shape[-1])
                packed["T" + key] = np.ascontiguousarray(value[..., rows, cols])
                continue
        packed["R" + key] = value

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, order=np.array(list(arrays)), **packed)
    print("content hash", content_hash(arrays))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: pack.py INPUT.npz OUTPUT.packed.npz")
    pack(sys.argv[1], sys.argv[2])
