"""
Phase 3 - Step 3.2: Train Final Frozen ROI-SSR Models on All 384 Cohort-1 Subjects
=================================================================================
Trains frozen production models for all 21 feature-point strategies using the optimal
(Kf*, Kp*) hyperparameters discovered in Phase 2.

Rules & Invariance Constraints:
- Trained strictly on all 384 Cohort-1 subjects (no train/val split).
- 100 New Mexico subjects are completely unseen (zero data leakage).
- Hyperparameters (Kf*, Kp*) are immutable from Phase 2 BestConfig/Summary.csv.
- Vectorized MultiOutput RidgeCV identical to Phase 2.
- Artifacts saved per strategy in Data/NewRun2/FinalModels/N{num_pts:02d}/.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

repo_root = Path(__file__).resolve().parents[2]
sys.path.append(str(repo_root / "training-baseline"))
import SupportingTools.SupportingTools as sp


# ---------------------------------------------------------------------------
# High-Performance Exact Vectorized Multi-Output RidgeCV
# ---------------------------------------------------------------------------
def fit_vectorized_ridge_cv(
    X: np.ndarray,
    Y: np.ndarray,
    alphas: np.ndarray = np.logspace(-6, 6, 13),
    cv_folds: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fits MultiOutput RidgeCV across all target columns in Y.
    Identical to Phase 2 grid search implementation.
    """
    n_samples, n_features = X.shape
    n_targets = Y.shape[1]

    kf = KFold(n_splits=cv_folds, shuffle=False)
    cv_scores = np.zeros((len(alphas), n_targets), dtype=np.float64)

    for tr_idx, va_idx in kf.split(X):
        X_tr, y_tr = X[tr_idx], Y[tr_idx]
        X_va, y_va = X[va_idx], Y[va_idx]

        mean_x = np.mean(X_tr, axis=0)
        mean_y = np.mean(y_tr, axis=0)
        X_tr_c = X_tr - mean_x
        y_tr_c = y_tr - mean_y
        X_va_c = X_va - mean_x

        XtX = X_tr_c.T @ X_tr_c
        XtY = X_tr_c.T @ y_tr_c
        eigvals, V = np.linalg.eigh(XtX)
        Vt_XtY = V.T @ XtY

        for a_idx, alpha in enumerate(alphas):
            inv_d = 1.0 / (eigvals + alpha)
            W = V @ (inv_d[:, None] * Vt_XtY)
            y_pred = X_va_c @ W + mean_y
            mse = np.mean((y_va - y_pred) ** 2, axis=0)
            cv_scores[a_idx] += -mse

    cv_scores /= float(cv_folds)
    best_alpha_indices = np.argmax(cv_scores, axis=0)
    best_alphas = alphas[best_alpha_indices]

    # Final fit on all training data
    mean_X_full = np.mean(X, axis=0)
    mean_Y_full = np.mean(Y, axis=0)
    X_c = X - mean_X_full
    Y_c = Y - mean_Y_full

    XtX_full = X_c.T @ X_c
    XtY_full = X_c.T @ Y_c
    eigvals_full, V_full = np.linalg.eigh(XtX_full)
    Vt_XtY_full = V_full.T @ XtY_full

    W_final = np.zeros((n_features, n_targets), dtype=np.float64)
    for t in range(n_targets):
        alpha = best_alphas[t]
        W_final[:, t] = V_full @ (1.0 / (eigvals_full + alpha) * Vt_XtY_full[:, t])

    intercept_final = mean_Y_full - mean_X_full @ W_final
    return W_final, intercept_final, best_alphas


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------
def train_final_models(force_retrain: bool = False):
    print("=" * 75)
    print("Phase 3 - Step 3.2: Training Final Frozen ROI Models on 384 Cohort-1 Subjects")
    print("=" * 75)
    t0_all = time.time()

    data_root = repo_root / "training-baseline" / "Data"
    new_train_root = repo_root / "training-roi"
    tmpl_dir = data_root / "Template" / "PelvisBonesMuscles"
    norm_dir = data_root / "NormalizedStructures"

    # 1. Load Phase 2 Best Configurations
    summary_path = new_train_root / "Data" / "NewRun2" / "CrossValidation" / "ROIBased" / "StatisticalShapeRegression" / "BestConfig" / "Summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Phase 2 Summary.csv missing at {summary_path}")
    df_configs = pd.read_csv(summary_path)
    print(f"Loaded {len(df_configs)} optimal configurations from Phase 2 BestConfig/Summary.csv.")

    # 2. Template and ROI definitions
    temp_bm = sp.readMesh(str(tmpl_dir / "TempPelvisBoneMuscles.ply"))
    all_features = sp.readPointsFromPPFile(str(tmpl_dir / "FeatureSelectionProtocol" / "AllFeaturePoints.pp"))

    strat_file = tmpl_dir / "FeatureSelectionProtocol" / "FeatureSelectionIndexStrategies.txt"
    with open(strat_file, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    strategies = [[int(x.strip()) for x in l.split(",") if x.strip()] for l in lines]

    assembly_rois = [
        ("PelvicMuscle", "TempPelvisMuscles.ply"),
        ("LeftIliumBone", "TempPelvisBoneMesh_LeftIlium.ply"),
        ("RightIliumBone", "TempPelvisBoneMesh_RightIlium.ply"),
        ("SacrumBone", "TempPelvisBoneMesh_Sacrum.ply"),
        ("LeftSacroiliacJoint", "TempPelvisBoneMesh_LeftSacroiliacJoint.ply"),
        ("RightSacroiliacJoint", "TempPelvisBoneMesh_RightSacroiliacJoint.ply"),
        ("PubicJoint", "TempPelvisBoneMesh_PubicJoint.ply"),
    ]

    print("Mapping ROI indices on template mesh...")
    kdtree_bm = cKDTree(temp_bm.vertices)
    roi_indices = {}
    roi_counts = {}
    for name, fname in assembly_rois:
        m = trimesh.load(str(tmpl_dir / fname), process=False)
        _, idxs = kdtree_bm.query(m.vertices)
        roi_indices[name] = idxs
        roi_counts[name] = len(m.vertices)

    # 3. Load all 384 Cohort-1 subject IDs
    subject_id_path = data_root / "SubjectIDs.txt"
    all_sids = [l.strip() for l in open(subject_id_path) if l.strip()]
    cohort1_sids = all_sids[:384]
    n_train = len(cohort1_sids)
    print(f"Loading {n_train} Cohort-1 normalized meshes into memory...")

    subject_meshes = np.zeros((n_train, 17851, 3), dtype=np.float32)
    t_load = time.time()
    for idx, sid in enumerate(cohort1_sids):
        mesh_p = norm_dir / f"{sid}-NormalizedPelvicBoneMuscle.ply"
        m = sp.readMesh(str(mesh_p))
        subject_meshes[idx] = m.vertices.astype(np.float32)
    print(f"Loaded {n_train} meshes in {time.time()-t_load:.2f}s.")

    # Pre-extract ROI submesh vertices for all 384 training subjects
    ROI_train = {}
    for name, _ in assembly_rois:
        r_idxs = roi_indices[name]
        ROI_train[name] = subject_meshes[:, r_idxs, :].reshape(n_train, -1).astype(np.float32)

    # Output directory for final models
    models_root = new_train_root / "Data" / "NewRun2" / "FinalModels"
    models_root.mkdir(parents=True, exist_ok=True)

    # 4. Train each strategy model
    dummy_mesh = sp.cloneMesh(temp_bm)
    trained_count = 0

    for _, row in df_configs.iterrows():
        s_idx = int(row["strategy_index"])
        num_pts = int(row["num_features"])
        best_kf = int(row["best_kf"])
        best_kp = int(row["best_kp"])
        cv_mean = float(row["mean_validation_error"])
        cv_std = float(row["std_validation_error"])

        model_dir = models_root / f"N{num_pts:02d}"
        model_dir.mkdir(parents=True, exist_ok=True)
        artifacts_path = model_dir / "model_artifacts.npz"
        config_path = model_dir / "config.json"

        if artifacts_path.exists() and config_path.exists() and not force_retrain:
            print(f"Strategy {s_idx:>2}/20 (N={num_pts:>2}): Model already exists -> skipping.")
            continue

        t_strat = time.time()
        strat_points = strategies[s_idx]
        assert len(strat_points) == num_pts

        # A. Landmark coordinates via template barycentric interpolation
        temp_feat = all_features[strat_points]
        bary_coords, bary_idxs = sp.computeBarycentricCoordinates(temp_bm, temp_feat)

        F_train = np.zeros((n_train, num_pts * 3), dtype=np.float64)
        for i in range(n_train):
            dummy_mesh.vertices = subject_meshes[i]
            f_pts = sp.reconstructPointsFromBaryCentric(dummy_mesh, bary_coords, bary_idxs)
            F_train[i] = f_pts.reshape(-1)

        # B. Feature Preprocessing & PCA(Kf*)
        scaler_F = StandardScaler().fit(F_train)
        F_tr_s = scaler_F.transform(F_train)

        pca_F = PCA(n_components=best_kf, random_state=42).fit(F_tr_s)
        f_tr = pca_F.transform(F_tr_s)

        scaler_param_f = StandardScaler().fit(f_tr)
        f_tr_norm = scaler_param_f.transform(f_tr)

        # C. ROI Structure Preprocessing, PCA(Kp*), and Multi-Output RidgeCV
        save_arrays = {
            "scaler_F_mean": scaler_F.mean_,
            "scaler_F_scale": scaler_F.scale_,
            "pca_F_components": pca_F.components_,
            "pca_F_mean": pca_F.mean_,
            "scaler_param_f_mean": scaler_param_f.mean_,
            "scaler_param_f_scale": scaler_param_f.scale_,
            "bary_coords": bary_coords,
            "bary_idxs": bary_idxs,
        }

        roi_alphas = {}
        for name, _ in assembly_rois:
            Y_tr = ROI_train[name]
            scaler_Y = StandardScaler().fit(Y_tr)
            Y_tr_s = scaler_Y.transform(Y_tr)

            pca_Y = PCA(n_components=best_kp, random_state=42).fit(Y_tr_s)
            p_tr = pca_Y.transform(Y_tr_s)

            scaler_param_Y = StandardScaler().fit(p_tr)
            p_tr_norm = scaler_param_Y.transform(p_tr)

            W, intercept, best_alphas = fit_vectorized_ridge_cv(f_tr_norm, p_tr_norm)

            save_arrays[f"{name}_scaler_Y_mean"] = scaler_Y.mean_
            save_arrays[f"{name}_scaler_Y_scale"] = scaler_Y.scale_
            save_arrays[f"{name}_pca_Y_components"] = pca_Y.components_
            save_arrays[f"{name}_pca_Y_mean"] = pca_Y.mean_
            save_arrays[f"{name}_scaler_param_Y_mean"] = scaler_param_Y.mean_
            save_arrays[f"{name}_scaler_param_Y_scale"] = scaler_param_Y.scale_
            save_arrays[f"{name}_W"] = W
            save_arrays[f"{name}_intercept"] = intercept
            save_arrays[f"{name}_best_alphas"] = best_alphas

            roi_alphas[name] = [float(a) for a in best_alphas]

        # Save artifacts npz
        np.savez_compressed(str(artifacts_path), **save_arrays)

        # Save metadata config JSON
        meta = {
            "strategy_index": s_idx,
            "num_features": num_pts,
            "best_kf": best_kf,
            "best_kp": best_kp,
            "phase2_cv_mean_error_mm": cv_mean,
            "phase2_cv_std_error_mm": cv_std,
            "n_training_subjects": n_train,
            "training_cohort": "Cohort 1 (384 subjects)",
            "selected_feature_indices": strat_points,
            "assembly_rois": [r[0] for r in assembly_rois],
            "roi_counts": {r[0]: roi_counts[r[0]] for r in assembly_rois},
            "created_at": datetime.datetime.now().isoformat(),
            "status": "FROZEN_FINAL_MODEL"
        }
        with open(config_path, "w") as f:
            json.dump(meta, f, indent=2)

        trained_count += 1
        print(f"Strategy {s_idx:>2}/20 (N={num_pts:>2}): Trained & frozen in {time.time()-t_strat:.2f}s | Kf*={best_kf:>3}, Kp*={best_kp:>3}, CV={cv_mean:.4f} mm")

    print(f"\n[SUCCESS] Trained {trained_count} final ROI models in {time.time()-t0_all:.2f}s!")
    print(f"All models saved under: {models_root}")


if __name__ == "__main__":
    train_final_models()
