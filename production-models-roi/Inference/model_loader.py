"""
Production Model Loader Module
==============================
Discovers, validates, and loads frozen ROI-SSR production packages and
topology maps for standalone, zero-leakage, ultra-fast real-time inference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class LoadedModel:
    """Holds all in-memory matrices, vectors, and metadata for a frozen strategy."""
    strategy_name: str
    num_features: int
    kf: int
    kp: int
    feature_ids: list[int]
    assembly_rois: list[str]

    # Preprocessing & Latent Feature PCA
    scaler_F_mean: np.ndarray
    scaler_F_scale: np.ndarray
    pca_F_components: np.ndarray
    pca_F_mean: np.ndarray
    scaler_param_f_mean: np.ndarray
    scaler_param_f_scale: np.ndarray

    # Template Landmark barycentric mapping
    bary_coords: np.ndarray
    bary_idxs: np.ndarray

    # Per-ROI Model Dict
    roi_models: dict[str, dict[str, np.ndarray]]

    # Ultra-Fast Pre-Folded Pelvis Projection Matrices
    W_pelvis: np.ndarray     # (Kf, 17851 * 3) float32
    b_pelvis: np.ndarray     # (17851 * 3,) float32

    # Topology & Assembly
    faces: np.ndarray
    reference_vertices: np.ndarray
    roi_indices: dict[str, np.ndarray]
    roi_counts: dict[str, int]
    metadata: dict[str, Any]


_MODEL_CACHE: dict[str, LoadedModel] = {}


def get_default_production_dir() -> Path:
    """Returns the canonical ProductionModel directory relative to this module."""
    module_dir = Path(__file__).resolve().parent
    prod_dir = module_dir.parent / "ProductionModel"
    if not prod_dir.is_dir():
        repo_root = Path(__file__).resolve().parents[2]
        prod_dir = repo_root / "production-models-roi" / "ProductionModel"
    return prod_dir


def load_production_model(strategy: str = "N38", prod_root: str | Path | None = None) -> LoadedModel:
    """
    Loads and caches a frozen production model strategy (e.g., 'N38', 'N30', 'N15').

    Parameters:
        strategy: Strategy identifier (e.g. 'N38', 'N30', 'N15', '38', 38).
        prod_root: Optional custom directory path to ProductionModel/.

    Returns:
        LoadedModel instance ready for low-latency inference.
    """
    strat_str = str(strategy).strip().upper()
    if not strat_str.startswith("N"):
        try:
            num = int(strat_str)
            strat_str = f"N{num:02d}"
        except ValueError:
            pass

    if strat_str in _MODEL_CACHE:
        return _MODEL_CACHE[strat_str]

    prod_dir = Path(prod_root) if prod_root else get_default_production_dir()
    model_dir = prod_dir / strat_str

    if not model_dir.is_dir():
        available = sorted([d.name for d in prod_dir.iterdir() if d.is_dir() and d.name.startswith("N")])
        raise FileNotFoundError(
            f"Production model '{strat_str}' not found in {prod_dir}.\nAvailable strategies: {available}"
        )

    # 1. Load Topology
    topo_p = prod_dir / "template_mesh_topology.npz"
    if not topo_p.is_file():
        raise FileNotFoundError(f"Missing master template topology: {topo_p}")
    topo_data = np.load(str(topo_p))
    faces = topo_data["faces"]
    ref_verts = topo_data["reference_vertices"]

    # 2. Load Metadata and Feature Config
    with open(model_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 3. Load Model Artifacts
    artifacts_p = model_dir / "model_artifacts.npz"
    if not artifacts_p.is_file():
        raise FileNotFoundError(f"Missing model weights: {artifacts_p}")
    w = np.load(str(artifacts_p))

    assembly_rois = meta["assembly_rois"]
    roi_indices = {}
    roi_counts = {}
    roi_models = {}

    kf = meta["Kf"]
    W_pelvis = np.zeros((kf, 17851 * 3), dtype=np.float32)
    b_pelvis = np.zeros(17851 * 3, dtype=np.float32)

    coord_offsets = np.array([0, 1, 2], dtype=np.int32)

    for name in assembly_rois:
        idx_key = f"roi_idx_{name}"
        if idx_key in topo_data:
            roi_indices[name] = topo_data[idx_key]
        else:
            raise KeyError(f"Missing ROI index mask '{idx_key}' in template_mesh_topology.npz")
        idxs = roi_indices[name]
        roi_counts[name] = len(idxs)

        # Coordinate indices in flattened (17851 * 3) mesh
        coord_idxs = (idxs[:, None] * 3 + coord_offsets[None, :]).reshape(-1)

        W = w[f"{name}_W"].astype(np.float32)
        intercept = w[f"{name}_intercept"].astype(np.float32)
        s_p = w[f"{name}_scaler_param_Y_scale"].astype(np.float32)
        m_p = w[f"{name}_scaler_param_Y_mean"].astype(np.float32)
        V = w[f"{name}_pca_Y_components"].astype(np.float32)
        m_pca = w[f"{name}_pca_Y_mean"].astype(np.float32)
        s_y = w[f"{name}_scaler_Y_scale"].astype(np.float32)
        m_y = w[f"{name}_scaler_Y_mean"].astype(np.float32)

        # Mathematical folding:
        # roi = ((f_norm @ W + intercept) * s_p + m_p) @ V + m_pca) * s_y + m_y
        #     = f_norm @ (W * s_p @ V * s_y) + ((intercept * s_p + m_p) @ V + m_pca) * s_y + m_y
        W_p = W * s_p[None, :]
        b_p = intercept * s_p + m_p
        W_scaled = W_p @ V
        b_scaled = b_p @ V + m_pca
        W_roi = W_scaled * s_y[None, :]
        b_roi = b_scaled * s_y + m_y

        W_pelvis[:, coord_idxs] = W_roi
        b_pelvis[coord_idxs] = b_roi

        roi_models[name] = {
            "W_roi": W_roi,
            "b_roi": b_roi,
            "scaler_Y_mean": m_y,
            "scaler_Y_scale": s_y,
            "pca_Y_components": V,
            "pca_Y_mean": m_pca,
            "scaler_param_Y_mean": m_p,
            "scaler_param_Y_scale": s_p,
            "W": W,
            "intercept": intercept,
        }

    loaded = LoadedModel(
        strategy_name=strat_str,
        num_features=meta["num_features"],
        kf=kf,
        kp=meta["Kp"],
        feature_ids=meta["feature_ids"],
        assembly_rois=assembly_rois,
        scaler_F_mean=w["scaler_F_mean"].astype(np.float32),
        scaler_F_scale=w["scaler_F_scale"].astype(np.float32),
        pca_F_components=w["pca_F_components"].astype(np.float32),
        pca_F_mean=w["pca_F_mean"].astype(np.float32),
        scaler_param_f_mean=w["scaler_param_f_mean"].astype(np.float32),
        scaler_param_f_scale=w["scaler_param_f_scale"].astype(np.float32),
        bary_coords=w["bary_coords"],
        bary_idxs=w["bary_idxs"],
        roi_models=roi_models,
        W_pelvis=W_pelvis,
        b_pelvis=b_pelvis,
        faces=faces,
        reference_vertices=ref_verts,
        roi_indices=roi_indices,
        roi_counts=roi_counts,
        metadata=meta,
    )

    _MODEL_CACHE[strat_str] = loaded
    return loaded
