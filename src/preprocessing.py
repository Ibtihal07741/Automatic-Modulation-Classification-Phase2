
import json
import os

import numpy as np
from sklearn.model_selection import train_test_split

from data_loader import (class_names, encode_labels, load_label_map, load_rml2016,
                         save_label_map, verify_dataset_file)

EPS = 1e-12                                   # protects against division by zero
EXPECTED_PER_PAIR = {"train": 700, "val": 150, "test": 150}   # frames per (modulation, SNR)
METHODS = ("raw", "l2", "standardize")        # the three methods of the assignment study
OPTIONAL_METHODS = ("l2_rms", "standardize_global")           # extra ablations (optional)
SPLIT_FILE = "split_indices.npz"
LABEL_FILE = "label_map.json"
CONFIG_FILE = "preprocessing_config.json"


# --------------------------------------------------------------------------------------
# 1. Stratified split
# --------------------------------------------------------------------------------------
def make_split(y, snrs, seed=42, train=0.70, val=0.15, test=0.15):
    """Stratified split on the joint key (class, SNR). Returns dict of sorted index arrays.

    Two calls of train_test_split: first 70 % / 30 %, then the 30 % is cut in half
    (15 % validation + 15 % test). Both calls use the same stratification key, so each
    (modulation, SNR) pair gives 700 / 150 / 150 of its 1000 frames.
    """
    assert abs(train + val + test - 1.0) < 1e-9
    y, snrs = np.asarray(y), np.asarray(snrs)
    idx = np.arange(len(y))
    strat = np.array([f"{a}_{b}" for a, b in zip(y, snrs)])   # e.g. "3_-10"
    idx_train, idx_tmp = train_test_split(
        idx, test_size=val + test, stratify=strat, random_state=seed, shuffle=True)
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=test / (val + test), stratify=strat[idx_tmp],
        random_state=seed, shuffle=True)
    return {"train": np.sort(idx_train).astype(np.int64),
            "val": np.sort(idx_val).astype(np.int64),
            "test": np.sort(idx_test).astype(np.int64)}


def make_group_ids(y, snrs):
    """One integer id per (class, SNR) pair, 0..(n_classes * n_snr - 1). y must be integers."""
    y, snrs = np.asarray(y), np.asarray(snrs)
    snr_levels = np.unique(snrs)
    snr_index = np.searchsorted(snr_levels, snrs)             # 0..19
    return y.astype(np.int64) * len(snr_levels) + snr_index


def verify_split(split, y, snrs, expected_per_pair=None):
    """Raise AssertionError if the split is not exactly what the assignment requires.

    Checks: (1) no overlap, (2) every example in exactly one subset, (3) subset sizes,
    (4) every (class, SNR) pair has exactly the expected count in every subset
    (a pair that is missing from a subset gives count 0 and fails).
    """
    expected_per_pair = expected_per_pair or EXPECTED_PER_PAIR
    y, snrs = np.asarray(y), np.asarray(snrs)
    n = len(y)
    tr, va, te = split["train"], split["val"], split["test"]

    for a, b, name in ((tr, va, "train/val"), (tr, te, "train/test"), (va, te, "val/test")):
        assert np.intersect1d(a, b).size == 0, f"overlap between {name}"

    all_idx = np.concatenate([tr, va, te])
    assert all_idx.size == n and np.array_equal(np.sort(all_idx), np.arange(n)), \
        "some examples are missing, duplicated or out of range"

    gid = make_group_ids(y, snrs)
    n_groups = int(gid.max()) + 1
    for name in ("train", "val", "test"):
        ix = split[name]
        assert len(ix) == expected_per_pair[name] * n_groups, f"wrong size of {name}"
        counts = np.bincount(gid[ix], minlength=n_groups)
        assert counts.shape == (n_groups,) and (counts == expected_per_pair[name]).all(), \
            f"{name}: not every (class, SNR) pair has {expected_per_pair[name]} examples"
    return True


def split_is_reproducible(y, snrs, split, seed=42):
    """Regenerate the split with the same seed and compare it with the given one."""
    again = make_split(y, snrs, seed=seed)
    return all(np.array_equal(split[k], again[k]) for k in ("train", "val", "test"))


def save_split(out_dir, split, label_map, seed, dataset_sha256=""):
    """Write split_indices.npz (+ metadata) and label_map.json into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, SPLIT_FILE),
             train=split["train"], val=split["val"], test=split["test"],
             seed=np.array(seed), dataset_sha256=np.array(dataset_sha256))
    save_label_map(label_map, os.path.join(out_dir, LABEL_FILE))


def load_split(out_dir):
    """Return ({'train','val','test'} index arrays, label_map)."""
    z = np.load(os.path.join(out_dir, SPLIT_FILE), allow_pickle=False)
    split = {k: z[k] for k in ("train", "val", "test")}
    return split, load_label_map(os.path.join(out_dir, LABEL_FILE))


def load_split_metadata(out_dir):
    z = np.load(os.path.join(out_dir, SPLIT_FILE), allow_pickle=False)
    return {"seed": int(z["seed"]), "dataset_sha256": str(z["dataset_sha256"])}


# --------------------------------------------------------------------------------------
# 2. Normalization candidates. Input and output shape: (N, 2, T); output dtype float32.
# --------------------------------------------------------------------------------------
def _check_input(X):
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError(f"expected an array of shape (N, 2, T), got {X.shape}")
    return X


def assert_finite(A, name="array"):
    """Stop with an error if the array contains NaN or Inf."""
    if not np.isfinite(A).all():
        raise FloatingPointError(f"NaN or Inf found in {name}")


def raw_identity(X):
    """Method C: keep the original I/Q values (only the dtype is made float32)."""
    return _check_input(X).astype(np.float32, copy=False)


def l2_normalize(X, eps=EPS):
    """Method A: per-frame L2 normalization.

    Each frame (all 2 x T values: I AND Q together) is divided by its own L2 norm, so that
    every frame ends with norm 1. Uses only the frame itself -> no dataset statistic, no
    leakage. Keeps ratios inside the frame (relative amplitude, phase, I/Q ratio) and
    removes only the absolute scale of the frame. max(norm, eps) avoids 0/0 on an all-zero
    frame without changing the other frames.
    """
    X = _check_input(X).astype(np.float32, copy=False)
    flat = X.reshape(len(X), -1)                          # (N, 2*T): one row per frame
    norm = np.linalg.norm(flat, axis=1, keepdims=True)    # (N, 1)
    norm = np.maximum(norm, eps)
    return (flat / norm).reshape(X.shape).astype(np.float32)


def rms_normalize(X, eps=EPS):
    """Optional variant of A: unit average power per complex sample (= l2_normalize * sqrt(T)).

    Same information as method A; only the numeric scale is larger (about 0.7 per value
    instead of about 0.06), which is useful to separate 'information' from 'scale' effects.
    """
    X = _check_input(X)
    return (l2_normalize(X, eps) * np.sqrt(X.shape[2])).astype(np.float32)


def fit_standardizer(X_train, per_channel=True):
    """Method B (fit step): mean and std estimated on the TRAINING subset only.

    per_channel=True : separate mean/std for I and Q, shape (1, 2, 1)
    per_channel=False: one mean/std shared by I and Q (keeps the I/Q amplitude ratio)
    Accumulation is done in float64 because the values are tiny (about 0.006).
    """
    X_train = _check_input(X_train)
    if per_channel:
        mean = X_train.mean(axis=(0, 2), keepdims=True, dtype=np.float64)   # (1, 2, 1)
        std = X_train.std(axis=(0, 2), keepdims=True, dtype=np.float64)     # (1, 2, 1)
    else:
        mean = np.full((1, 2, 1), X_train.mean(dtype=np.float64))
        std = np.full((1, 2, 1), X_train.std(dtype=np.float64))
    return mean.astype(np.float32), np.maximum(std, EPS).astype(np.float32)


def apply_standardizer(X, mean, std):
    """Method B (apply step): the SAME training-derived mean/std for train, val and test."""
    X = _check_input(X)
    return ((X - mean) / std).astype(np.float32)


def _validate_method(method):
    if method not in METHODS + OPTIONAL_METHODS:
        raise ValueError(f"unknown method '{method}', choose from {METHODS + OPTIONAL_METHODS}")


def fit_preprocessor(method, X_train):
    """Return a JSON-serialisable dict with everything needed to preprocess other subsets."""
    _validate_method(method)
    if method in ("standardize", "standardize_global"):
        mean, std = fit_standardizer(X_train, per_channel=(method == "standardize"))
        return {"method": method, "mean": mean.ravel().tolist(), "std": std.ravel().tolist()}
    return {"method": method}                                # raw, l2, l2_rms: nothing to fit


def apply_preprocessor(method, X, params):
    """Apply a preprocessing method; raises an error if NaN/Inf appear."""
    _validate_method(method)
    if params.get("method", method) != method:
        raise ValueError("params were fitted for a different method")
    if method == "raw":
        out = raw_identity(X)
    elif method == "l2":
        out = l2_normalize(X)
    elif method == "l2_rms":
        out = rms_normalize(X)
    else:                                                    # standardize / standardize_global
        mean = np.asarray(params["mean"], dtype=np.float32).reshape(1, 2, 1)
        std = np.asarray(params["std"], dtype=np.float32).reshape(1, 2, 1)
        out = apply_standardizer(X, mean, std)
    assert_finite(out, f"preprocessed data ({method})")
    return out


# --------------------------------------------------------------------------------------
# 3. Shared pipeline
# --------------------------------------------------------------------------------------
def build_datasets(X, y, snr, split, method="l2", params=None, shuffle_train_seed=42,
                   subsets=("train", "val", "test")):
    """Create X_/y_/snr_/idx_ arrays for the requested subsets with ONE preprocessing method.

    * Statistics (standardize only) are fitted on the training subset, unless params is given.
    * shuffle_train_seed: the saved indices are sorted (= grouped by class), so the training
      rows are put in a fixed pseudo-random order; the SET of training frames is unchanged.
    * subsets=("train", "val") never touches the test frames (use it during development).
    """
    _validate_method(method)
    y, snr = np.asarray(y), np.asarray(snr)
    idx = {name: np.asarray(split[name]) for name in subsets}
    if params is None:
        params = fit_preprocessor(method, X[split["train"]])      # TRAINING subset only
    if "train" in idx and shuffle_train_seed is not None:
        order = np.random.RandomState(shuffle_train_seed).permutation(len(idx["train"]))
        idx["train"] = idx["train"][order]
    out = {"method": method, "params": params}
    for name in subsets:
        ix = idx[name]
        out[f"X_{name}"] = apply_preprocessor(method, X[ix], params)   # (N, 2, 128) float32
        out[f"y_{name}"] = y[ix]
        out[f"snr_{name}"] = snr[ix]
        out[f"idx_{name}"] = ix
    return out


def make_config(method, params, seed, sha256, size_bytes, status):
    """Dictionary written to preprocessing_config.json (the single shared configuration)."""
    return {
        "schema_version": 1,
        "status": status,
        "dataset": {
            "name": "RadioML RML2016.10a",
            "file_name": "RML2016.10a_dict.pkl",
            "size_bytes": int(size_bytes),
            "sha256": sha256,
            "x_shape": [220000, 2, 128],
            "x_dtype": "float32",
            "n_classes": 11,
            "ordering": ("modulations alphabetical (outer loop), SNR ascending (inner loop), "
                         "1000 frames per pair"),
        },
        "split": {
            "seed": int(seed),
            "ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
            "stratified_on": "(modulation, SNR) pair",
            "per_pair_counts": dict(EXPECTED_PER_PAIR),
            "sizes": {"train": 154000, "val": 33000, "test": 33000},
            "indices_file": SPLIT_FILE,
            "indices_sorted_ascending": True,
            "train_shuffle_seed": int(seed),
        },
        "preprocessing": {
            "method": method,
            "params": params,
            "eps": EPS,
            "available_methods": list(METHODS + OPTIONAL_METHODS),
            "fit_on": "training subset only (only the 'standardize*' methods have fitted statistics)",
        },
        "label_map_file": LABEL_FILE,
    }


def save_config(out_dir, cfg):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, CONFIG_FILE), "w") as f:
        json.dump(cfg, f, indent=2)


def load_config(out_dir):
    with open(os.path.join(out_dir, CONFIG_FILE)) as f:
        return json.load(f)


def load_shared_data(data_path, splits_dir="splits", subsets=("train", "val", "test"),
                     check_hash=True):
    """ONE call that gives Members 4 and 5 identical data.

    Steps: verify the dataset file -> load X -> encode labels with the saved label map ->
    load and verify the saved split -> apply the preprocessing chosen in the config.
    Returns the dict of build_datasets plus 'label_map', 'class_names' and 'config'.
    Tip: during development use subsets=("train", "val") so the test frames are not built.
    """
    cfg = load_config(splits_dir)
    if check_hash:
        verify_dataset_file(data_path, cfg["dataset"]["sha256"],
                            cfg["dataset"]["size_bytes"], strict=True)
    X, mods, snr = load_rml2016(data_path)
    split, label_map = load_split(splits_dir)
    _, y = encode_labels(mods, label_map)
    verify_split(split, y, snr)
    pp = cfg["preprocessing"]
    ds = build_datasets(X, y, snr, split, method=pp["method"], params=pp.get("params"),
                        shuffle_train_seed=cfg["split"]["train_shuffle_seed"], subsets=subsets)
    ds["label_map"] = label_map
    ds["class_names"] = class_names(label_map)
    ds["config"] = cfg
    return ds
