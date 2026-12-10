"""
Inference Preprocessing & Feature Validation Module
===================================================
Handles feature validation, dimension checking, sanity assertions, and
standard scaling for the ROI-SSR inference engine.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np


class FeatureValidationError(ValueError):
    """Raised when input feature coordinates fail validation checks."""
    pass


def validate_feature_input(
    features: np.ndarray | list,
    expected_points: int,
    expected_ids: list[int] | None = None,
    provided_ids: list[int] | None = None,
) -> np.ndarray:
    """
    Validates input feature points before model execution.

    Checks:
    - Finite numerical values (no NaN, Inf).
    - Correct shape: (N, 3) or (N*3,).
    - Expected number of points matches strategy.
    - Matching feature IDs if ID list is supplied.
    - Coordinate range plausibility.

    Returns:
        Flattened 1D array of shape (N * 3,) with dtype float64.
    """
    # 1. Convert to numpy array
    try:
        arr = np.asarray(features, dtype=np.float64)
    except Exception as e:
        raise FeatureValidationError(f"Could not convert input features to float64 array: {e}")

    # 2. Check finiteness
    if not np.all(np.isfinite(arr)):
        nan_count = np.sum(np.isnan(arr))
        inf_count = np.sum(np.isinf(arr))
        raise FeatureValidationError(
            f"Input features contain non-finite values (NaN: {nan_count}, Inf: {inf_count})."
        )

    # 3. Check shape and dimensions
    if arr.ndim == 2:
        if arr.shape[1] != 3:
            raise FeatureValidationError(
                f"2D feature array must have exactly 3 coordinates (X, Y, Z) per row. Received shape: {arr.shape}."
            )
        n_pts = arr.shape[0]
        flat_arr = arr.reshape(-1)
    elif arr.ndim == 1:
        if arr.size % 3 != 0:
            raise FeatureValidationError(
                f"1D feature array length must be divisible by 3. Received length: {arr.size}."
            )
        n_pts = arr.size // 3
        flat_arr = arr
    else:
        raise FeatureValidationError(
            f"Features must be 1D (3*N) or 2D (N, 3) array. Received ndim={arr.ndim} with shape {arr.shape}."
        )

    # 4. Check point count
    if n_pts != expected_points:
        raise FeatureValidationError(
            f"Strategy requires exactly {expected_points} feature points ({expected_points * 3} coordinates), "
            f"but received {n_pts} points ({n_pts * 3} coordinates)."
        )

    # 5. Check feature IDs if provided
    if expected_ids is not None and provided_ids is not None:
        if len(provided_ids) != len(set(provided_ids)):
            raise FeatureValidationError("Input feature IDs contain duplicates.")
        if list(provided_ids) != list(expected_ids):
            missing = set(expected_ids) - set(provided_ids)
            unexpected = set(provided_ids) - set(expected_ids)
            msg = "Feature ID sequence does not match the strategy protocol."
            if missing:
                msg += f" Missing IDs: {sorted(list(missing))}."
            if unexpected:
                msg += f" Unexpected IDs: {sorted(list(unexpected))}."
            raise FeatureValidationError(msg)

    # 6. Coordinate system plausibility check (Pelvic coordinate range in meters or mm)
    coords_3d = flat_arr.reshape(-1, 3)
    span = np.ptp(coords_3d, axis=0)  # peak-to-peak span
    # Pelvis anatomically spans roughly 0.15m to 0.40m (or 150mm to 400mm)
    max_span = np.max(span)
    if max_span > 2000.0 or max_span < 0.01:
        raise FeatureValidationError(
            f"Input coordinates exhibit implausible spatial span: max dimension range is {max_span:.3f}. "
            "Please verify coordinate units (expected meters ~0.1-0.5 or mm ~100-500)."
        )

    return flat_arr


def load_features_from_file(file_path: str | Path) -> np.ndarray:
    """
    Loads feature coordinates from CSV, TXT, or PP (PickPoints XML) file.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Feature file not found: {path}")

    suffix = path.suffix.lower()

    if suffix in [".csv", ".txt"]:
        # Try delimiter auto-detection
        try:
            # Check for header
            df = None
            for sep in [",", " ", "\t", ";"]:
                try:
                    candidate = pd.read_csv(path, sep=sep, comment="#")
                    if candidate.shape[1] in [3, 4]:
                        df = candidate
                        break
                except Exception:
                    continue

            if df is None:
                raw_data = np.loadtxt(path, delimiter=",")
            else:
                # If columns are named x, y, z
                cols = [c for c in df.columns if str(c).strip().lower() in ["x", "y", "z"]]
                if len(cols) == 3:
                    raw_data = df[cols].values
                else:
                    raw_data = df.iloc[:, :3].values

            return np.asarray(raw_data, dtype=np.float64)
        except Exception as e:
            # Fallback to numpy loadtxt
            return np.loadtxt(path, dtype=np.float64)

    elif suffix == ".pp":
        # MeshLab PickedPoints XML format
        import xml.etree.ElementTree as ET
        tree = ET.parse(path)
        root = tree.getroot()
        points = []
        for pt in root.findall(".//point"):
            x = float(pt.attrib.get("x", 0.0))
            y = float(pt.attrib.get("y", 0.0))
            z = float(pt.attrib.get("z", 0.0))
            points.append([x, y, z])
        if not points:
            raise FeatureValidationError(f"No points found in .pp XML file: {path}")
        return np.array(points, dtype=np.float64)

    elif suffix == ".npy":
        return np.load(path)

    else:
        raise FeatureValidationError(f"Unsupported feature file format: {suffix}. Supported: .csv, .txt, .pp, .npy")
