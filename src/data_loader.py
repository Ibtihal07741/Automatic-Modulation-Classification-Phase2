"""Shared loader for RadioML RML2016.10a (prepared by Member 1 for the whole group).

Every member must load the data with this file so that row i of X is the SAME frame
for everybody. Ordering rule:
    modulations in alphabetical order (outer loop), SNR ascending (inner loop),
    1000 frames per (modulation, SNR) pair  ->  X.shape == (220000, 2, 128).
"""
import hashlib
import json
import os
import pickle

import numpy as np

# Fingerprint of the dataset file used by the group. These two values were printed by
# Member 1's notebook (first run). A different copy of the file (other bytes) fails the
# check, which protects the shared split indices from being applied to another version.
EXPECTED_SHA256 = "b29ccc25b00d0718cd3b70ffa9158662ec83f6d9b63ffd845c7bcbe3b3096e8c"
EXPECTED_SIZE_BYTES = 640_919_653


def sha256_of_file(path, chunk_size=1 << 20):
    """SHA-256 fingerprint of a file, read in 1 MiB chunks (the file is ~600 MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_dataset_file(path, expected_sha256=EXPECTED_SHA256,
                        expected_size=EXPECTED_SIZE_BYTES, strict=True):
    """Compare file size and SHA-256 with the group's reference values.

    strict=True  -> raise ValueError when they differ (default, used by load_shared_data)
    strict=False -> only print a warning
    Returns True when both values match.
    """
    size = os.path.getsize(path)
    digest = sha256_of_file(path)
    ok = (size == expected_size) and (digest == expected_sha256)
    if not ok:
        msg = (f"size={size:,} (expected {expected_size:,}); "
               f"sha256={digest} (expected {expected_sha256})")
        if strict:
            raise ValueError("Dataset file differs from the group's reference file: " + msg)
        print("WARNING:", msg)
    return ok


def load_rml2016(path):
    """Return X (N, 2, 128) float32, modulation names (N,), SNR values in dB (N,).

    Validates the structure while loading: dictionary type, 11 classes, 20 SNR levels,
    every (modulation, SNR) key present, every block of shape (1000, 2, 128), no NaN/Inf.
    """
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")  # the file was pickled with Python 2
    if not isinstance(data, dict):
        raise TypeError("Dataset must be a dictionary.")
    mods = sorted({k[0] for k in data})           # explicit sorting: dict order is arbitrary
    snrs = sorted({k[1] for k in data})
    if len(mods) != 11 or len(snrs) != 20:
        raise ValueError("Unexpected number of classes or SNR levels.")
    X, y, s = [], [], []
    for m in mods:
        for snr in snrs:
            if (m, snr) not in data:
                raise ValueError(f"Missing dataset key: {(m, snr)}")
            arr = np.asarray(data[(m, snr)])      # (1000, 2, 128)
            if arr.shape != (1000, 2, 128):
                raise ValueError(f"Invalid shape for {(m, snr)}: {arr.shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"NaN or Inf detected in {(m, snr)}")
            X.append(arr)
            y += [m] * arr.shape[0]
            s += [snr] * arr.shape[0]
    X = np.vstack(X).astype(np.float32)
    y, s = np.array(y), np.array(s)
    if X.shape != (220_000, 2, 128):
        raise ValueError(f"unexpected array shape {X.shape}")
    return X, y, s


def encode_labels(mod_names, label_map=None):
    """Map modulation names to integers 0..10.

    Without label_map: alphabetical order (the agreed mapping).
    With label_map   : the given mapping is reused; unknown names raise KeyError.
    Returns (label_map, y) where y is an int64 array.
    """
    names = [str(m) for m in mod_names]
    if label_map is None:
        label_map = {name: i for i, name in enumerate(sorted(set(names)))}
    else:
        unknown = set(names) - set(label_map)
        if unknown:
            raise KeyError(f"modulations missing from label_map: {sorted(unknown)}")
    y = np.array([label_map[m] for m in names], dtype=np.int64)
    return label_map, y


def class_names(label_map):
    """Class names ordered by integer label (use them for confusion-matrix axes)."""
    return [name for name, _ in sorted(label_map.items(), key=lambda kv: kv[1])]


def save_label_map(label_map, path):
    with open(path, "w") as f:
        json.dump({str(k): int(v) for k, v in label_map.items()}, f, indent=2)


def load_label_map(path):
    with open(path) as f:
        return {str(k): int(v) for k, v in json.load(f).items()}


if __name__ == "__main__":
    import sys
    X_, y_, s_ = load_rml2016(sys.argv[1])
    print(X_.shape, sorted(set(y_)), sorted(set(s_.tolist())))
