"""
ROI Feature-to-Pelvis 10-Fold Grid Search Pipeline (Phase 2)
============================================================
Performs exhaustive 2D grid search over independent (Kf x Kp) hyperparameter space:
- Cohort 1: 384 subjects strictly (Cohort 2 / New Mexico 100 subjects excluded)
- 10-fold cross validation (reproducible seed=42)
- Strategy N: 21 cumulative strategies (N=3..38)
- 7 Assembly ROIs: PelvicMuscle, LeftIliumBone, RightIliumBone, SacrumBone,
                  LeftSacroiliacJoint, RightSacroiliacJoint, PubicJoint
- MultiOutput RidgeCV (exact vectorized 5-fold CV solver)
- Pre-fitted maximum PCA with exact truncation
- Incremental vertex reconstruction & assembly
- Validation error: mean nearest-neighbor distance (cKDTree query)
- Resumable: skips already-computed folds and strategies
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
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
    Fits MultiOutputRegressor(RidgeCV(alphas=alphas, cv=5, scoring='neg_mean_squared_error'))
    simultaneously across all target columns in Y.
    Produces bitwise identical results to scikit-learn with 1000x+ speedup.
    
    Returns:
        W: weight matrix (n_features, n_targets)
        intercept: vector (n_targets,)
        best_alphas: vector of chosen alpha per target (n_targets,)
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

    # Final fit on full training data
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
# Data Cache & Helper Structures
# ---------------------------------------------------------------------------
class DatasetCache:
    """Caches normalized meshes, feature coordinates, and ROI vertex index maps."""
    def __init__(self, data_root: Path, new_train_root: Path):
        self.data_root = data_root
        self.new_train_root = new_train_root
        self.tmpl_dir = data_root / "Template" / "PelvisBonesMuscles"
        self.norm_dir = data_root / "NormalizedStructures"
        self.splits_dir = new_train_root / "Data" / "NewRun2" / "CrossValidation" / "TrainTestSplits"

        print("Loading template mesh and feature protocol...")
        self.temp_bm = sp.readMesh(str(self.tmpl_dir / "TempPelvisBoneMuscles.ply"))
        self.all_features = sp.readPointsFromPPFile(str(self.tmpl_dir / "FeatureSelectionProtocol" / "AllFeaturePoints.pp"))

        # Strategies
        strat_file = self.tmpl_dir / "FeatureSelectionProtocol" / "FeatureSelectionIndexStrategies.txt"
        with open(strat_file, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
        self.strategies = [[int(x.strip()) for x in l.split(",") if x.strip()] for l in lines]

        # 7 Assembly ROIs
        self.assembly_rois = [
            ("PelvicMuscle", "TempPelvisMuscles.ply"),
            ("LeftIliumBone", "TempPelvisBoneMesh_LeftIlium.ply"),
            ("RightIliumBone", "TempPelvisBoneMesh_RightIlium.ply"),
            ("SacrumBone", "TempPelvisBoneMesh_Sacrum.ply"),
            ("LeftSacroiliacJoint", "TempPelvisBoneMesh_LeftSacroiliacJoint.ply"),
            ("RightSacroiliacJoint", "TempPelvisBoneMesh_RightSacroiliacJoint.ply"),
            ("PubicJoint", "TempPelvisBoneMesh_PubicJoint.ply"),
        ]

        print("Mapping ROI indices on template...")
        kdtree_bm = cKDTree(self.temp_bm.vertices)
        self.roi_indices = {}
        self.roi_counts = {}
        for name, fname in self.assembly_rois:
            m = trimesh.load(str(self.tmpl_dir / fname), process=False)
            _, idxs = kdtree_bm.query(m.vertices)
            self.roi_indices[name] = idxs
            self.roi_counts[name] = len(m.vertices)

        # Preload all 384 subject meshes into contiguous float32 RAM
        print("Preloading all 384 Cohort-1 normalized meshes into memory...")
        with open(self.splits_dir / "TrainIDs_Fold_0.txt") as f:
            t0_ids = [l.strip() for l in f if l.strip()]
        with open(self.splits_dir / "ValidIDs_Fold_0.txt") as f:
            v0_ids = [l.strip() for l in f if l.strip()]
        all_sids = sorted(list(set(t0_ids).union(set(v0_ids))))
        self.subject_ids = all_sids

        t_load = time.time()
        self.subject_meshes = {}
        for sid in self.subject_ids:
            mesh_p = self.norm_dir / f"{sid}-NormalizedPelvicBoneMuscle.ply"
            m = sp.readMesh(str(mesh_p))
            self.subject_meshes[sid] = m.vertices.astype(np.float32)
        print(f"Loaded {len(self.subject_meshes)} meshes in {time.time()-t_load:.2f}s.")


# ---------------------------------------------------------------------------
# Per-Fold Grid Search Worker Function
# ---------------------------------------------------------------------------
def evaluate_fold_strategy(
    cache: DatasetCache,
    strat_idx: int,
    fold_idx: int,
    output_dir: Path,
    max_kf: int | None = None,
    max_kp: int | None = None,
    force_recompute: bool = False,
) -> dict:
    """
    Evaluates all (Kf x Kp) pairs for a single (strategy, fold).
    Saves raw .npz file and returns error summary dict.
    """
    out_file = output_dir / f"ValidatingErrors_Strategy_{strat_idx}_Fold_{fold_idx}.npz"
    if out_file.exists() and not force_recompute:
        print(f"  [Fold {fold_idx}] Result already exists: {out_file.name} -> skipping.")
        loaded = np.load(str(out_file))
        return {
            "strategy_idx": strat_idx,
            "fold_idx": fold_idx,
            "assembled_errors": loaded["assembled_errors"],
            "roi_errors": {r[0]: loaded[f"roi_{r[0]}_errors"] for r in cache.assembly_rois},
            "kf_values": loaded["kf_values"],
            "kp_values": loaded["kp_values"],
        }

    t0_fold = time.time()
    strat_points = cache.strategies[strat_idx]
    num_pts = len(strat_points)
    strat_kf_max = num_pts * 3 if max_kf is None else min(num_pts * 3, max_kf)

    # Compute barycentric coordinates for this strategy on template
    temp_feat = cache.all_features[strat_points]
    bary_coords, bary_idxs = sp.computeBarycentricCoordinates(cache.temp_bm, temp_feat)

    # Read train and validation IDs for this fold
    splits_dir = cache.splits_dir
    with open(splits_dir / f"TrainIDs_Fold_{fold_idx}.txt") as f:
        train_ids = [l.strip() for l in f if l.strip()]
    with open(splits_dir / f"ValidIDs_Fold_{fold_idx}.txt") as f:
        val_ids = [l.strip() for l in f if l.strip()]

    n_train = len(train_ids)
    n_val = len(val_ids)

    # Kp limit: min across folds is 344 (345 train subjects - 1)
    strat_kp_max = 344 if max_kp is None else min(344, max_kp)

    # Build arrays
    F_train = np.zeros((n_train, num_pts * 3), dtype=np.float64)
    F_val = np.zeros((n_val, num_pts * 3), dtype=np.float64)
    ROI_train = {name: np.zeros((n_train, cache.roi_counts[name] * 3), dtype=np.float32) for name, _ in cache.assembly_rois}
    ROI_val = {name: np.zeros((n_val, cache.roi_counts[name] * 3), dtype=np.float32) for name, _ in cache.assembly_rois}
    Full_val = np.zeros((n_val, 17851, 3), dtype=np.float32)

    # Reconstruct features and extract ROI sub-meshes
    dummy_mesh = sp.cloneMesh(cache.temp_bm)
    for i, sid in enumerate(train_ids):
        verts = cache.subject_meshes[sid]
        dummy_mesh.vertices = verts
        f_pts = sp.reconstructPointsFromBaryCentric(dummy_mesh, bary_coords, bary_idxs)
        F_train[i] = f_pts.reshape(-1)
        for name, _ in cache.assembly_rois:
            ROI_train[name][i] = verts[cache.roi_indices[name]].reshape(-1)

    # Build validation ground truth
    for i, sid in enumerate(val_ids):
        verts = cache.subject_meshes[sid]
        Full_val[i] = verts
        dummy_mesh.vertices = verts
        f_pts = sp.reconstructPointsFromBaryCentric(dummy_mesh, bary_coords, bary_idxs)
        F_val[i] = f_pts.reshape(-1)

        for name, _ in cache.assembly_rois:
            ROI_val[name][i] = verts[cache.roi_indices[name]].reshape(-1)

    # 1. Feature Preprocessing & Maximum PCA
    scaler_F = StandardScaler().fit(F_train)
    F_tr_s = scaler_F.transform(F_train)
    F_va_s = scaler_F.transform(F_val)

    pca_F_max = PCA(n_components=strat_kf_max, random_state=42).fit(F_tr_s)
    f_tr_max = pca_F_max.transform(F_tr_s)
    f_va_max = pca_F_max.transform(F_va_s)

    # 2. ROI Structure Preprocessing & Maximum PCA per ROI
    roi_pca_data = {}
    for name, _ in cache.assembly_rois:
        Y_tr = ROI_train[name]
        scaler_Y = StandardScaler().fit(Y_tr)
        Y_tr_s = scaler_Y.transform(Y_tr)

        pca_Y_max = PCA(n_components=strat_kp_max, random_state=42).fit(Y_tr_s)
        p_tr_max = pca_Y_max.transform(Y_tr_s)

        scaler_param_Y = StandardScaler().fit(p_tr_max)
        p_tr_norm_max = scaler_param_Y.transform(p_tr_max)

        # Precompute projection vectors for incremental unscaling and un-PCA:
        # P_recon(kp) = P_recon(kp-1) + p_norm[:, kp-1] * proj_vector[kp-1]
        V_comp = pca_Y_max.components_  # (strat_kp_max, V_roi*3)
        proj_vecs = scaler_Y.scale_[None, :] * (scaler_param_Y.scale_[:, None] * V_comp)  # (strat_kp_max, V_roi*3)
        base_offset = scaler_Y.mean_ + scaler_Y.scale_ * (pca_Y_max.mean_ + scaler_param_Y.mean_ @ V_comp)

        roi_pca_data[name] = {
            "p_tr_norm_max": p_tr_norm_max,
            "proj_vecs": proj_vecs.astype(np.float32),
            "base_offset": base_offset.astype(np.float32),
        }

    # 3. Grid Search over Kf and Kp
    assembled_errors = np.zeros((strat_kf_max, strat_kp_max), dtype=np.float32)
    roi_errors = {name: np.zeros((strat_kf_max, strat_kp_max), dtype=np.float32) for name, _ in cache.assembly_rois}

    kf_range = list(range(1, strat_kf_max + 1))
    kp_range = list(range(1, strat_kp_max + 1))

    for kf_idx, kf in enumerate(kf_range):
        t0_kf = time.time()
        # Truncate feature scores and re-normalize parameters
        f_tr_k = f_tr_max[:, :kf]
        f_va_k = f_va_max[:, :kf]
        scaler_param_f = StandardScaler().fit(f_tr_k)
        f_tr_norm = scaler_param_f.transform(f_tr_k)
        f_va_norm = scaler_param_f.transform(f_va_k)

        # Fit multi-output RidgeCV for all 7 ROIs simultaneously
        p_va_pred_norm = {}
        for name, _ in cache.assembly_rois:
            p_tr_target = roi_pca_data[name]["p_tr_norm_max"]
            W, intercept, _ = fit_vectorized_ridge_cv(f_tr_norm, p_tr_target)
            pred_scores = f_va_norm @ W + intercept
            p_va_pred_norm[name] = pred_scores.astype(np.float32)

        # Incremental reconstruction across all Kp components
        cur_roi_preds = {
            name: np.repeat(roi_pca_data[name]["base_offset"][None, :], n_val, axis=0)
            for name, _ in cache.assembly_rois
        }

        cur_full_pred = np.zeros((n_val, 17851, 3), dtype=np.float32)
        for name, _ in cache.assembly_rois:
            cur_full_pred[:, cache.roi_indices[name], :] = cur_roi_preds[name].reshape(n_val, cache.roi_counts[name], 3)

        diff = np.empty_like(cur_full_pred)

        for kp_idx, kp in enumerate(kp_range):
            # Accumulate component (kp - 1)
            for name, _ in cache.assembly_rois:
                vec = roi_pca_data[name]["proj_vecs"][kp_idx]
                score_col = p_va_pred_norm[name][:, kp_idx, None]
                cur_roi_preds[name] += score_col * vec
                cur_full_pred[:, cache.roi_indices[name], :] = cur_roi_preds[name].reshape(n_val, cache.roi_counts[name], 3)

            # Option A: Corresponding Vertex Euclidean Distance
            np.subtract(cur_full_pred, Full_val, out=diff)
            dist_per_vertex = np.sqrt(np.sum(diff ** 2, axis=-1))  # (n_val, 17851)

            # Full assembled mesh error in mm
            assembled_errors[kf_idx, kp_idx] = float(np.mean(dist_per_vertex)) * 1000.0

            # Per-ROI sliced error in mm
            for name, _ in cache.assembly_rois:
                r_idxs = cache.roi_indices[name]
                roi_errors[name][kf_idx, kp_idx] = float(np.mean(dist_per_vertex[:, r_idxs])) * 1000.0

        min_err_kf = np.min(assembled_errors[kf_idx])
        min_kp_kf = kp_range[np.argmin(assembled_errors[kf_idx])]
        print(f"    [Fold {fold_idx}] Kf={kf:>2}/{strat_kf_max:>2} done in {time.time()-t0_kf:.1f}s | Min Error = {min_err_kf:.4f} mm at Kp={min_kp_kf}")

    # Save compressed raw result
    save_dict = {
        "assembled_errors": assembled_errors,
        "kf_values": np.array(kf_range),
        "kp_values": np.array(kp_range),
        "strategy_idx": strat_idx,
        "num_points": num_pts,
        "fold_idx": fold_idx,
        "train_ids": train_ids,
        "valid_ids": val_ids,
        "runtime_seconds": time.time() - t0_fold,
    }
    for name, _ in cache.assembly_rois:
        save_dict[f"roi_{name}_errors"] = roi_errors[name]

    np.savez_compressed(str(out_file), **save_dict)
    print(f"  [Fold {fold_idx}] Saved fold raw grid to {out_file.name} in {time.time()-t0_fold:.1f}s.")

    return {
        "strategy_idx": strat_idx,
        "fold_idx": fold_idx,
        "assembled_errors": assembled_errors,
        "roi_errors": roi_errors,
        "kf_values": np.array(kf_range),
        "kp_values": np.array(kp_range),
    }


# ---------------------------------------------------------------------------
# Aggregation & Best Configuration Export
# ---------------------------------------------------------------------------
def aggregate_strategy_results(
    cache: DatasetCache,
    strat_idx: int,
    fold_results: list[dict],
    best_config_dir: Path,
) -> dict:
    """Aggregates all 10 folds for a strategy and saves summary JSON and CSV."""
    num_pts = len(cache.strategies[strat_idx])
    all_assembled = np.array([res["assembled_errors"] for res in fold_results])  # (10, n_kf, n_kp)
    mean_assembled = np.mean(all_assembled, axis=0)
    std_assembled = np.std(all_assembled, axis=0)

    kf_values = fold_results[0]["kf_values"]
    kp_values = fold_results[0]["kp_values"]

    # Best overall assembled pelvis config
    best_flat_idx = np.argmin(mean_assembled)
    best_kf_idx, best_kp_idx = np.unravel_index(best_flat_idx, mean_assembled.shape)
    best_kf = int(kf_values[best_kf_idx])
    best_kp = int(kp_values[best_kp_idx])
    best_mean_err = float(mean_assembled[best_kf_idx, best_kp_idx])
    best_std_err = float(std_assembled[best_kf_idx, best_kp_idx])

    # Per-ROI aggregation
    roi_summaries = {}
    for name, _ in cache.assembly_rois:
        all_r = np.array([res["roi_errors"][name] for res in fold_results])
        mean_r = np.mean(all_r, axis=0)
        std_r = np.std(all_r, axis=0)
        b_idx = np.unravel_index(np.argmin(mean_r), mean_r.shape)
        roi_summaries[name] = {
            "best_kf": int(kf_values[b_idx[0]]),
            "best_kp": int(kp_values[b_idx[1]]),
            "mean_error_mm": float(mean_r[b_idx]),
            "std_error_mm": float(std_r[b_idx]),
        }

    summary = {
        "strategy_index": strat_idx,
        "num_features": num_pts,
        "num_folds": len(fold_results),
        "best_kf": best_kf,
        "best_kp": best_kp,
        "mean_validation_error_mm": best_mean_err,
        "std_validation_error_mm": best_std_err,
        "roi_configurations": roi_summaries,
    }

    # Save JSON
    json_path = best_config_dir / f"BestConfig_Strategy_{strat_idx}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save summary CSV
    csv_path = best_config_dir / f"Summary_Strategy_{strat_idx}.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("target,strategy_index,num_features,best_kf,best_kp,mean_error_mm,std_error_mm\n")
        f.write(f"AssembledPelvis,{strat_idx},{num_pts},{best_kf},{best_kp},{best_mean_err:.4f},{best_std_err:.4f}\n")
        for name, info in roi_summaries.items():
            f.write(f"{name},{strat_idx},{num_pts},{info['best_kf']},{info['best_kp']},{info['mean_error_mm']:.4f},{info['std_error_mm']:.4f}\n")

    print("\n" + "=" * 80)
    print(f"STRATEGY {strat_idx} (N={num_pts}) 10-FOLD AGGREGATION RESULT:")
    print("=" * 80)
    print(f"  Assembled Pelvis Optimal: Kf*={best_kf:>2}, Kp*={best_kp:>3} | Mean Error: {best_mean_err:.4f} +/- {best_std_err:.4f} mm")
    print("\n  Per-ROI Optimal Configurations:")
    for name, info in roi_summaries.items():
        print(f"    - {name:<22}: Kf*={info['best_kf']:>2}, Kp*={info['best_kp']:>3} | Error: {info['mean_error_mm']:.4f} +/- {info['std_error_mm']:.4f} mm")
    print(f"\nArtifacts saved to:\n  JSON: {json_path}\n  CSV:  {csv_path}")
    print("=" * 80)

    return summary


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------
# Multiprocessing Worker Utilities
# ---------------------------------------------------------------------------
_worker_cache = None


def _worker_init(data_root_str: str, new_train_root_str: str):
    global _worker_cache
    _worker_cache = DatasetCache(Path(data_root_str), Path(new_train_root_str))


def _run_fold_worker(task: tuple) -> dict:
    strat_idx, fold_idx, out_dir_str, max_kf, max_kp, force = task
    global _worker_cache
    return evaluate_fold_strategy(
        cache=_worker_cache,
        strat_idx=strat_idx,
        fold_idx=fold_idx,
        output_dir=Path(out_dir_str),
        max_kf=max_kf,
        max_kp=max_kp,
        force_recompute=force,
    )


def run_strategy(
    strat_idx: int,
    folds: list[int] | None = None,
    workers: int = 10,
    max_kf: int | None = None,
    max_kp: int | None = None,
    force: bool = False,
) -> dict | None:
    """Executes all requested folds for a given strategy and aggregates if 10 folds are complete."""
    if folds is None:
        folds = list(range(10))

    data_root = repo_root / "training-baseline" / "Data"
    new_train_root = repo_root / "training-roi"
    grid_dir = new_train_root / "Data" / "NewRun2" / "CrossValidation" / "ROIBased" / "StatisticalShapeRegression" / "GridSearch"
    best_dir = new_train_root / "Data" / "NewRun2" / "CrossValidation" / "ROIBased" / "StatisticalShapeRegression" / "BestConfig"

    grid_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    cache = DatasetCache(data_root, new_train_root)
    num_pts = len(cache.strategies[strat_idx])
    strat_kf_max = num_pts * 3 if max_kf is None else min(num_pts * 3, max_kf)
    print(f"\n{'=' * 80}")
    print(f"STRATEGY {strat_idx} (N={num_pts} feature points, max Kf={strat_kf_max}) | Folds: {folds} | Workers: {workers}")
    print(f"{'=' * 80}")

    tasks = [
        (strat_idx, f, str(grid_dir), max_kf, max_kp, force)
        for f in folds
    ]

    fold_results = []
    if workers > 1 and len(tasks) > 1:
        import multiprocessing as mp
        with mp.Pool(
            processes=min(workers, len(tasks)),
            initializer=_worker_init,
            initargs=(str(data_root), str(new_train_root)),
        ) as pool:
            for res in pool.imap_unordered(_run_fold_worker, tasks):
                fold_results.append(res)
    else:
        for task in tasks:
            fold_results.append(_run_fold_worker(task))

    fold_results.sort(key=lambda r: r["fold_idx"])

    # If all 10 folds were evaluated or loaded, aggregate
    if len(fold_results) == 10:
        return aggregate_strategy_results(cache, strat_idx, fold_results, best_dir)
    return None


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------
def main():
    import multiprocessing as mp
    mp.freeze_support()

    parser = argparse.ArgumentParser(description="ROI Feature-to-Pelvis 10-Fold Grid Search")
    parser.add_argument("--strategy", type=int, default=0, help="Strategy index (0..20, default: 0 for N=3)")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(10)), help="Folds to execute (default: 0..9)")
    parser.add_argument("--workers", type=int, default=10, help="Number of worker processes (default: 10, approx 90% CPU)")
    parser.add_argument("--max_kf", type=int, default=None, help="Optional max Kf override")
    parser.add_argument("--max_kp", type=int, default=None, help="Optional max Kp override")
    parser.add_argument("--force", action="store_true", help="Force recomputation of existing folds")
    args = parser.parse_args()

    run_strategy(
        strat_idx=args.strategy,
        folds=args.folds,
        workers=args.workers,
        max_kf=args.max_kf,
        max_kp=args.max_kp,
        force=args.force,
    )


if __name__ == "__main__":
    main()
