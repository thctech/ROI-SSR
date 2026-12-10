"""
Preprocessing pipeline for AI Pelvis Prediction (3-38 points).
Validates input landmarks, computes rigid Procrustes alignment to statistical canonical frame,
and projects into PCA_F latent feature space.
"""

from typing import Any, List, Optional, Tuple
import math
import numpy as np

from app.config import TOTAL_LANDMARK_POINTS, MIN_PREDICTION_POINTS


class PreprocessingError(Exception):
    """Raised when preprocessing or input validation fails."""
    pass


def compute_rigid_procrustes_alignment(
    source_points: np.ndarray,
    reference_points: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes optimal rigid transformation (rotation R, translation t)
    aligning source_points (N, 3) to reference_points (N, 3) via SVD (Procrustes).
    Preserves exact anatomical scale (no scaling).

    Returns:
        (aligned_points, R, t) where aligned = (R @ source.T).T + t
    """
    src = np.asarray(source_points, dtype=np.float64)
    tgt = np.asarray(reference_points, dtype=np.float64)

    src_centroid = src.mean(axis=0)
    tgt_centroid = tgt.mean(axis=0)

    src_c = src - src_centroid
    tgt_c = tgt - tgt_centroid

    H = src_c.T @ tgt_c
    U, _S, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    # Ensure right-handed proper rotation (det(R) = +1)
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    t = tgt_centroid - R @ src_centroid
    aligned = (R @ src.T).T + t

    return aligned, R, t


def find_optimal_rigid_alignment(
    source_points: np.ndarray,
    reference_points: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Finds the optimal orientation and rigid Procrustes alignment (rotation R, translation t)
    aligning source_points (N, 3) to reference_points (N, 3).

    Robust to coordinate axis permutation and handedness (e.g. DICOM LPS vs RAS vs MeshLab/Unity).
    Tests all 48 orthogonal orientation matrices and selects the one with minimum residual RMSE.

    Returns:
        (aligned_points, R_align, t_align, M_orient)
        where aligned_points = (R_align @ (source @ M_orient.T).T).T + t_align
        and inverse is: source = ((aligned - t_align) @ R_align) @ M_orient
    """
    from itertools import permutations, product

    src = np.asarray(source_points, dtype=np.float64)
    ref = np.asarray(reference_points, dtype=np.float64)

    best_rmse = float("inf")
    best_M = np.eye(3, dtype=np.float64)
    best_aligned = src
    best_R = np.eye(3, dtype=np.float64)
    best_t = np.zeros(3, dtype=np.float64)

    for perm in permutations([0, 1, 2]):
        for signs in product([1, -1], repeat=3):
            M = np.zeros((3, 3), dtype=np.float64)
            for i, p in enumerate(perm):
                M[i, p] = signs[i]

            # Enforce proper rotation only (no reflections): det(M) must be +1
            # Preserves patient anatomy chirality (left is left, right is right)
            if round(np.linalg.det(M)) != 1:
                continue

            cand = src @ M.T
            aligned, R, t = compute_rigid_procrustes_alignment(cand, ref)
            rmse = float(np.sqrt(((aligned - ref) ** 2).sum(axis=1).mean()))
            if rmse < best_rmse:
                best_rmse = rmse
                best_M = M
                best_aligned = aligned
                best_R = R
                best_t = t

    return best_aligned, best_R, best_t, best_M


# Anatomically symmetric bilateral landmark pairs for 38-point template
BILATERAL_PAIRS_38 = [
    (0, 1), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
    (17, 18), (19, 20), (21, 22), (24, 25), (26, 27), (28, 29),
    (30, 31), (32, 33), (34, 35), (36, 37)
]


def auto_correct_bilateral_pairs(
    source_points: np.ndarray,
    reference_points: np.ndarray,
    aligned_points: np.ndarray,
) -> Tuple[np.ndarray, list, bool]:
    """
    Detects and auto-corrects individual bilateral landmark pairs that were accidentally clicked
    with inverted Left/Right orientation.
    Evaluates pairs in the aligned coordinate space where source and reference share orientation.
    Only swaps a pair if doing so strictly and significantly reduces distance to reference.
    """
    src = np.asarray(source_points, dtype=np.float64)
    ref = np.asarray(reference_points, dtype=np.float64)
    aligned = np.asarray(aligned_points, dtype=np.float64)
    n_pts = len(src)

    active_pairs = [(p1, p2) for p1, p2 in BILATERAL_PAIRS_38 if p1 < n_pts and p2 < n_pts]
    if not active_pairs:
        return src, [], False

    swapped = []
    corrected_src = src.copy()
    for p1, p2 in active_pairs:
        d_orig = np.sum((aligned[p1] - ref[p1]) ** 2) + np.sum((aligned[p2] - ref[p2]) ** 2)
        d_swap = np.sum((aligned[p2] - ref[p1]) ** 2) + np.sum((aligned[p1] - ref[p2]) ** 2)
        # Require substantial improvement (> 30 mm improvement per pair) to avoid accidental swaps
        if d_swap < d_orig and (d_orig - d_swap) > (0.03 ** 2):
            swapped.append((p1, p2))
            corrected_src[p1] = src[p2]
            corrected_src[p2] = src[p1]

    return corrected_src, swapped, len(swapped) > 0


def prepare_input(
    raw_vector_meters: np.ndarray,
    model: Any,
    pca_f: Any = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Preprocesses the raw feature vector (in meters):
    1. Validates finite numbers and minimum points (>= 3)
    2. Auto-corrects any inverted bilateral Left/Right landmark pairs
    3. Robust Procrustes alignment to statistical reference landmarks
    4. Normalization and PCA projection
    5. Structure-ready latent parameter scaling

    Returns:
        (f_norm_or_latent, F_aligned_vector, R_align, t_align, M_orient)
    """
    if raw_vector_meters is None or len(raw_vector_meters) < MIN_PREDICTION_POINTS * 3:
        n_have = len(raw_vector_meters) // 3 if raw_vector_meters is not None else 0
        raise PreprocessingError(
            f"At least {MIN_PREDICTION_POINTS} points required for reconstruction, got {n_have}."
        )

    if not np.all(np.isfinite(raw_vector_meters)):
        raise PreprocessingError("Input feature vector contains NaN or Inf values.")

    # Check if model is ROI-based ModelContainer
    if hasattr(model, "is_roi_mode") and model.is_roi_mode:
        core = getattr(model, "per_roi_model", None)
        artifacts = core.parts[core.rois[0]] if core is not None else model.artifacts
        n_pts = model.best_n
        expected_coords = n_pts * 3
        src_vec = raw_vector_meters[:expected_coords]

        src_3d = src_vec.reshape(n_pts, 3)
        ref_3d = artifacts["scaler_F_mean"].reshape(n_pts, 3)

        # Optimal Rigid Procrustes Alignment (proper rotation, det(M) = +1)
        aligned_3d, R_align, t_align, M_orient = find_optimal_rigid_alignment(src_3d, ref_3d)

        # Bilateral swap check in aligned canonical space
        src_corrected, swapped_pairs, did_swap = auto_correct_bilateral_pairs(src_3d, ref_3d, aligned_3d)
        if did_swap:
            aligned_3d, R_align, t_align, M_orient = find_optimal_rigid_alignment(src_corrected, ref_3d)

        F = aligned_3d.reshape(1, expected_coords)

        # Feature StandardScaler transform
        scaler_F_mean = artifacts["scaler_F_mean"]
        scaler_F_scale = artifacts["scaler_F_scale"]
        F_scaled = (F - scaler_F_mean) / scaler_F_scale

        # Feature PCA_F projection
        pca_F_mean = artifacts["pca_F_mean"]
        pca_F_components = artifacts["pca_F_components"]
        f_latent = (F_scaled - pca_F_mean) @ pca_F_components.T

        # Parameter scaling
        scaler_param_f_mean = artifacts["scaler_param_f_mean"]
        scaler_param_f_scale = artifacts["scaler_param_f_scale"]
        f_norm = (f_latent - scaler_param_f_mean) / scaler_param_f_scale

        return f_norm, aligned_3d.flatten(), R_align, t_align, M_orient

    # Legacy model compatibility fallback
    scaler = getattr(model, "scaler_f", model)
    pca_f_comp = getattr(model, "pca_f", pca_f)
    n_pts = len(raw_vector_meters) // 3
    src_3d = raw_vector_meters.reshape(n_pts, 3)

    ref_landmarks = getattr(scaler, "mean_", None)
    R_align = None
    t_align = None
    M_orient = None

    if ref_landmarks is not None and len(ref_landmarks) == len(raw_vector_meters):
        ref_3d = ref_landmarks.reshape(n_pts, 3)
        aligned_3d, R_align, t_align, M_orient = find_optimal_rigid_alignment(src_3d, ref_3d)
        F = aligned_3d.reshape(1, -1)
    else:
        F = raw_vector_meters.reshape(1, -1)

    F_scaled = scaler.transform(F)
    f_latent = pca_f_comp.transform(F_scaled)

    return f_latent, F.flatten(), R_align, t_align, M_orient
