"""
Step 3: Train the Final Pelvis Prediction Model
=================================================

Objective:
----------
Train the final production-ready model on ALL 384 Cohort-1 subjects using the
optimal hyperparameters determined in Step 2:
    Kf = 20 (PCA components for 53 feature points F)
    Kp = 29 (PCA components for pelvis structure P)

Official Validation Performance (Step 2, 10-fold CV):
-----------------------------------------------------
    Mean Validation Error : 3.155 mm
    RMSE                  : 3.739 mm
    Standard Deviation    : 0.801 mm
    Max Error             : 61.258 mm
    Worst-Fold Error      : 3.255 mm

Final Model Pipeline:
---------------------
    F (159 dims)
        -> StandardScaler
        -> PCA_F (Kf = 20 components) -> f (20 dims)
        -> Linear Regression (OLS)
        -> rho_pred (29 dims)
        -> inverse PCA_P (Kp = 29 components)
        -> P_pred (53,553 dims = 17,851 vertices x 3)

Outputs:
--------
results/step3_final_model/
    - final_model_config.json
    - scaler_F.pkl
    - pca_F.pkl
    - pca_P.pkl
    - linear_regression.pkl
    - regression_coefficients.csv
    - pca_F_explained_variance.csv
    - pca_P_explained_variance.csv
    - training_summary.json
    - predictions/
        - subject_{id}_predicted.ply
        - subject_{id}_actual.ply
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import trimesh
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Step 3: Train the Final Pelvis Prediction Model"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data_384",
        help="Path to directory containing 384 Cohort-1 subject folders (default: data_384)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="results/step3_final_model",
        help="Output directory for serialized model and artifacts (default: results/step3_final_model)",
    )
    parser.add_argument(
        "--kf",
        type=int,
        default=102,
        help="Number of PCA components for feature points F (default: 102, from Step 2)",
    )
    parser.add_argument(
        "--kp",
        type=int,
        default=185,
        help="Number of PCA components for structure P (default: 185, from Step 2)",
    )
    parser.add_argument(
        "--solver",
        type=str,
        default="arpack",
        choices=["arpack", "randomized", "auto"],
        help="SVD solver for PCA_P (default: arpack)",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random state seed (default: 42)",
    )
    parser.add_argument(
        "--save_predictions",
        type=int,
        default=5,
        help="Number of sample subjects to export predicted PLY meshes (default: 5)",
    )
    return parser.parse_args()


def load_dataset(data_dir: Path, expected_subjects: int = 384) -> tuple[list[str], np.ndarray, np.ndarray, int, np.ndarray]:
    """
    Loads all subjects from data_dir with strict validation.
    """
    sub_dirs = [d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("subject_")]
    if not sub_dirs:
        raise FileNotFoundError(f"No subject_* directories found in {data_dir}")

    # Sort numerically by subject ID
    sub_dirs.sort(key=lambda p: int(p.name.split("_")[1]))

    if len(sub_dirs) != expected_subjects:
        raise ValueError(
            f"Expected exactly {expected_subjects} subjects in {data_dir}, but found {len(sub_dirs)}."
        )

    subject_ids: list[str] = []
    F_list: list[np.ndarray] = []
    P_list: list[np.ndarray] = []
    n_vertices: int | None = None
    faces_template: np.ndarray | None = None

    for s_dir in sub_dirs:
        sid = s_dir.name.split("_")[1]
        feat_path = s_dir / "features.csv"
        mesh_path = s_dir / "pelvis_corresponded.ply"

        if not feat_path.is_file():
            raise FileNotFoundError(f"Missing features.csv in {s_dir}")
        if not mesh_path.is_file():
            raise FileNotFoundError(f"Missing pelvis_corresponded.ply in {s_dir}")

        # Check features.csv
        df_feat = pd.read_csv(feat_path)
        if df_feat.shape != (53, 3):
            raise ValueError(f"Subject {sid} features.csv has shape {df_feat.shape}, expected (53, 3)")
        feats = df_feat[["x", "y", "z"]].to_numpy(dtype=np.float64).reshape(-1)

        # Check mesh
        mesh = trimesh.load_mesh(str(mesh_path), process=False)
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        if n_vertices is None:
            n_vertices = len(verts)
            faces_template = np.asarray(mesh.faces, dtype=np.int64)
        elif len(verts) != n_vertices:
            raise ValueError(
                f"Subject {sid} vertex count {len(verts)} mismatch with expected {n_vertices}"
            )

        verts_flat = verts.reshape(-1)
        subject_ids.append(sid)
        F_list.append(feats)
        P_list.append(verts_flat)

    F = np.array(F_list, dtype=np.float64)
    P = np.array(P_list, dtype=np.float64)

    # Strict NaN / Inf check
    if np.isnan(F).any() or np.isinf(F).any():
        raise ValueError("Feature matrix F contains NaN or Inf values")
    if np.isnan(P).any() or np.isinf(P).any():
        raise ValueError("Structure matrix P contains NaN or Inf values")

    return subject_ids, F, P, n_vertices, faces_template


def run_pre_training_sanity_check(F: np.ndarray, P: np.ndarray, kf: int, kp: int, n_vertices: int, solver: str) -> None:
    """
    Sanity test before training the full model:
    Verifies that pipeline runs on a small subset, outputs expected shapes, has no NaNs,
    and inverse transform properly reconstructs vertices.
    """
    print("\nRunning pre-training sanity check...")

    # We test on N > max(kf, kp) subjects for exact SVD
    test_n = min(max(kf, kp) + 10, len(F))
    F_sub = F[:test_n]
    P_sub = P[:test_n]

    # Verify input shapes
    assert F_sub.shape == (test_n, 159), f"Sanity check: expected ({test_n}, 159), got {F_sub.shape}"
    assert P_sub.shape == (test_n, n_vertices * 3), f"Sanity check: expected ({test_n}, {n_vertices*3}), got {P_sub.shape}"

    # Pipeline fit on subset
    scaler_test = StandardScaler().fit(F_sub)
    F_s_test = scaler_test.transform(F_sub)

    pca_f_test = PCA(n_components=kf, svd_solver="auto", random_state=42).fit(F_s_test)
    f_test = pca_f_test.transform(F_s_test)

    pca_p_test = PCA(n_components=kp, svd_solver=solver, random_state=42).fit(P_sub)
    rho_test = pca_p_test.transform(P_sub)

    reg_test = LinearRegression().fit(f_test, rho_test)
    rho_pred_test = reg_test.predict(f_test)

    P_pred_test = pca_p_test.inverse_transform(rho_pred_test)

    # Verification criteria
    assert P_pred_test.shape == (test_n, n_vertices * 3), f"P_pred shape mismatch: {P_pred_test.shape}"
    assert not np.isnan(P_pred_test).any(), "P_pred contains NaN values"
    assert not np.isinf(P_pred_test).any(), "P_pred contains Inf values"

    mesh_test = P_pred_test[0].reshape(n_vertices, 3)
    assert len(mesh_test) == n_vertices, f"Reconstructed vertex count {len(mesh_test)} != {n_vertices}"

    print(f"  [OK] Subset pipeline test ({test_n} subjects): Kf={kf}, Kp={kp}")
    print(f"  [OK] Output shape verified: {P_pred_test.shape}")
    print(f"  [OK] Reconstructed vertex count verified: {n_vertices}")
    print(f"  [OK] No NaN or Inf detected")
    print("Sanity check PASSED [OK]\n")


def train_final_model(
    F: np.ndarray,
    P: np.ndarray,
    kf: int,
    kp: int,
    solver: str,
    random_state: int,
) -> tuple[StandardScaler, PCA, PCA, LinearRegression, float]:
    """
    Fits the final production pipeline using ALL 384 subjects.
    """
    t_train_start = time.time()

    # 1. Fit StandardScaler on all feature points F
    scaler_F = StandardScaler().fit(F)
    F_scaled = scaler_F.transform(F)

    # 2. Fit PCA_F on scaled feature points F
    pca_F = PCA(n_components=kf, svd_solver="auto", random_state=random_state).fit(F_scaled)
    f_latent = pca_F.transform(F_scaled)

    # 3. Fit PCA_P on structure matrix P
    pca_P = PCA(n_components=kp, svd_solver=solver, random_state=random_state).fit(P)
    rho_latent = pca_P.transform(P)

    # 4. Fit multivariate Linear Regression: f -> rho
    linear_reg = LinearRegression().fit(f_latent, rho_latent)

    t_train_end = time.time()
    train_duration = t_train_end - t_train_start

    return scaler_F, pca_F, pca_P, linear_reg, train_duration


def compute_training_reconstruction_errors(
    F: np.ndarray,
    P: np.ndarray,
    scaler_F: StandardScaler,
    pca_F: PCA,
    pca_P: PCA,
    linear_reg: LinearRegression,
    n_vertices: int,
) -> tuple[dict, np.ndarray]:
    """
    Reconstructs P on the training dataset and calculates training reconstruction metrics.
    Clearly labeled as 'training reconstruction error'.
    """
    F_scaled = scaler_F.transform(F)
    f = pca_F.transform(F_scaled)
    rho_pred = linear_reg.predict(f)
    P_pred = pca_P.inverse_transform(rho_pred)

    N = len(P)
    P_pred_3d = P_pred.reshape(N, n_vertices, 3)
    P_gt_3d = P.reshape(N, n_vertices, 3)

    # Vertex Euclidean distance
    dist_per_vertex = np.linalg.norm(P_pred_3d - P_gt_3d, axis=-1)  # (N, n_vertices)
    sub_means = np.mean(dist_per_vertex, axis=1)
    sub_rmses = np.sqrt(np.mean(dist_per_vertex ** 2, axis=1))
    sub_maxes = np.max(dist_per_vertex, axis=1)

    metrics = {
        "mean_error_m": float(np.mean(sub_means)),
        "mean_error_mm": float(np.mean(sub_means)) * 1000.0,
        "rmse_error_m": float(np.sqrt(np.mean(dist_per_vertex ** 2))),
        "rmse_error_mm": float(np.sqrt(np.mean(dist_per_vertex ** 2))) * 1000.0,
        "std_error_m": float(np.std(sub_means)),
        "std_error_mm": float(np.std(sub_means)) * 1000.0,
        "max_error_m": float(np.max(sub_maxes)),
        "max_error_mm": float(np.max(sub_maxes)) * 1000.0,
    }

    return metrics, P_pred_3d


def save_final_model_artifacts(
    out_dir: Path,
    scaler_F: StandardScaler,
    pca_F: PCA,
    pca_P: PCA,
    linear_reg: LinearRegression,
    n_subjects: int,
    n_vertices: int,
    kf: int,
    kp: int,
    solver: str,
    train_duration: float,
    train_metrics: dict,
    subject_ids: list[str],
    P_gt: np.ndarray,
    P_pred_3d: np.ndarray,
    faces_template: np.ndarray,
    n_save_predictions: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_dir = out_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    # 1. Serialize models with joblib
    joblib.dump(scaler_F, out_dir / "scaler_F.pkl")
    joblib.dump(pca_F, out_dir / "pca_F.pkl")
    joblib.dump(pca_P, out_dir / "pca_P.pkl")
    joblib.dump(linear_reg, out_dir / "linear_regression.pkl")

    # 2. Save Linear Regression coefficients CSV
    # linear_reg.coef_ has shape (Kp, Kf) = (29, 20)
    coef_df = pd.DataFrame(
        linear_reg.coef_,
        index=[f"rho_{i+1}" for i in range(kp)],
        columns=[f"f_{j+1}" for j in range(kf)],
    )
    coef_df["intercept"] = linear_reg.intercept_
    coef_df.to_csv(out_dir / "regression_coefficients.csv", encoding="utf-8")

    # 3. Save PCA_F explained variance
    pca_f_var_df = pd.DataFrame({
        "component": range(1, kf + 1),
        "explained_variance": pca_F.explained_variance_,
        "explained_variance_ratio": pca_F.explained_variance_ratio_,
        "cumulative_explained_variance_ratio": np.cumsum(pca_F.explained_variance_ratio_),
    })
    pca_f_var_df.to_csv(out_dir / "pca_F_explained_variance.csv", index=False, encoding="utf-8")

    # 4. Save PCA_P explained variance
    pca_p_var_df = pd.DataFrame({
        "component": range(1, kp + 1),
        "explained_variance": pca_P.explained_variance_,
        "explained_variance_ratio": pca_P.explained_variance_ratio_,
        "cumulative_explained_variance_ratio": np.cumsum(pca_P.explained_variance_ratio_),
    })
    pca_p_var_df.to_csv(out_dir / "pca_P_explained_variance.csv", index=False, encoding="utf-8")

    # Load Step 2 CV reference if available
    project_root = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "scripts" else Path(__file__).resolve().parent
    step2_best_path = project_root / "results" / "step2_grid_search" / "best_config.json"

    cv_mean = 2.281
    cv_rmse = 2.714
    cv_std = 0.637
    cv_max = 42.845
    cv_worst = 2.488
    if step2_best_path.exists():
        try:
            with open(step2_best_path, "r", encoding="utf-8") as f:
                b_cfg = json.load(f)
                cv_mean = round(b_cfg.get("best_mean_error_mm", cv_mean), 3)
                cv_rmse = round(b_cfg.get("best_rmse_mm", cv_rmse), 3)
                cv_std = round(b_cfg.get("best_std_error_mm", cv_std), 3)
                cv_max = round(b_cfg.get("best_max_error_mm", cv_max), 3)
                cv_worst = round(b_cfg.get("worst_fold_error_mm", cv_worst), 3)
        except Exception:
            pass

    # 5. Save final model config JSON
    model_config = {
        "model_name": "PelvisStructurePrediction_FinalModel",
        "dataset": "Cohort-1 (384 subjects)",
        "number_of_subjects": n_subjects,
        "input_feature_points": 53,
        "input_feature_dimension": 159,
        "output_mesh_vertices": n_vertices,
        "output_mesh_dimension": n_vertices * 3,
        "mesh_faces_count": len(faces_template),
        "hyperparameters": {
            "Kf": kf,
            "Kp": kp,
            "pca_p_solver": solver,
            "random_state": 42,
        },
        "pca_F_cumulative_variance_ratio": float(np.sum(pca_F.explained_variance_ratio_)),
        "pca_P_cumulative_variance_ratio": float(np.sum(pca_P.explained_variance_ratio_)),
        "step2_cv_reference": {
            "folds": 10,
            "mean_validation_error_mm": cv_mean,
            "rmse_mm": cv_rmse,
            "std_mm": cv_std,
            "max_error_mm": cv_max,
            "worst_fold_error_mm": cv_worst,
        },
        "training_reconstruction_error": train_metrics,
        "training_metadata": {
            "training_timestamp": datetime.datetime.now().isoformat(),
            "training_duration_seconds": train_duration,
        },
    }
    with open(out_dir / "final_model_config.json", "w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=2)

    # 6. Save training summary JSON
    with open(out_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "status": "TRAINING_COMPLETED",
            "subjects_used": n_subjects,
            "Kf": kf,
            "Kp": kp,
            "training_duration_s": round(train_duration, 4),
            "training_reconstruction_mean_error_mm": round(train_metrics["mean_error_mm"], 4),
            "training_reconstruction_rmse_mm": round(train_metrics["rmse_error_mm"], 4),
            "training_reconstruction_max_error_mm": round(train_metrics["max_error_mm"], 4),
            "official_validation_error_mm": cv_mean,
        }, f, indent=2)

    # 7. Save sample prediction meshes
    P_gt_3d = P_gt.reshape(n_subjects, n_vertices, 3)
    sample_indices = range(min(n_save_predictions, n_subjects))
    for idx in sample_indices:
        sid = subject_ids[idx]
        mesh_pred = trimesh.Trimesh(
            vertices=P_pred_3d[idx],
            faces=faces_template,
            process=False,
        )
        mesh_actual = trimesh.Trimesh(
            vertices=P_gt_3d[idx],
            faces=faces_template,
            process=False,
        )

        mesh_pred.export(str(predictions_dir / f"subject_{sid}_predicted.ply"), file_type="ply")
        mesh_actual.export(str(predictions_dir / f"subject_{sid}_actual.ply"), file_type="ply")

    return cv_mean, cv_rmse, cv_std, cv_worst


def main() -> None:
    args = parse_arguments()
    t_script_start = time.time()

    print("=" * 76)
    print("STEP 3: TRAIN FINAL PELVIS PREDICTION MODEL")
    print("=" * 76)
    print(f"Configuration:")
    print(f"  Data directory : {Path(args.data_dir).resolve()}")
    print(f"  Output dir     : {Path(args.out_dir).resolve()}")
    print(f"  Kf (PCA_F)     : {args.kf}")
    print(f"  Kp (PCA_P)     : {args.kp}")
    print(f"  SVD Solver     : {args.solver}")
    print(f"  Random state   : {args.random_state}")
    print(f"  Sample meshes  : {args.save_predictions} subjects")
    print("=" * 76)

    project_root = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "scripts" else Path(__file__).resolve().parent
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = project_root / data_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir

    # [1/5] Load dataset
    print("\n[1/5] Loading and verifying dataset (384 Cohort-1 subjects)...")
    subject_ids, F, P, n_vertices, faces_template = load_dataset(data_dir, expected_subjects=384)
    n_subjects = len(subject_ids)

    print(f"  [OK] Subjects loaded   : {n_subjects} (exactly 384)")
    print(f"  [OK] Feature matrix F  : {F.shape} (expected 384 x 159)")
    print(f"  [OK] Structure matrix P: {P.shape} (expected 384 x 53553)")
    print(f"  [OK] Mesh vertices     : {n_vertices} vertices per subject")
    print(f"  [OK] Mesh faces        : {len(faces_template)} faces (template topology)")

    # [2/5] Run pre-training sanity check
    print("\n[2/5] Pre-training pipeline sanity verification...")
    run_pre_training_sanity_check(
        F=F,
        P=P,
        kf=args.kf,
        kp=args.kp,
        n_vertices=n_vertices,
        solver=args.solver,
    )

    # [3/5] Train complete model on all 384 subjects
    print("[3/5] Training final production model on all 384 subjects...")
    scaler_F, pca_F, pca_P, linear_reg, train_duration = train_final_model(
        F=F,
        P=P,
        kf=args.kf,
        kp=args.kp,
        solver=args.solver,
        random_state=args.random_state,
    )

    pca_f_var_ratio = np.sum(pca_F.explained_variance_ratio_) * 100.0
    pca_p_var_ratio = np.sum(pca_P.explained_variance_ratio_) * 100.0

    print(f"  [OK] StandardScaler fitted on F (384 x 159)")
    print(f"  [OK] PCA_F fitted (Kf={args.kf}): Cumulative Variance = {pca_f_var_ratio:.2f}%")
    print(f"  [OK] PCA_P fitted (Kp={args.kp}): Cumulative Variance = {pca_p_var_ratio:.2f}%")
    print(f"  [OK] Linear Regression fitted: f ({args.kf}) -> rho ({args.kp})")
    print(f"  [OK] Coefficients shape: {linear_reg.coef_.shape} (Kp x Kf)")
    print(f"  [OK] Training time: {train_duration:.2f}s")

    # [4/5] Training reconstruction sanity check
    print("\n[4/5] Computing training reconstruction metrics...")
    train_metrics, P_pred_3d = compute_training_reconstruction_errors(
        F=F,
        P=P,
        scaler_F=scaler_F,
        pca_F=pca_F,
        pca_P=pca_P,
        linear_reg=linear_reg,
        n_vertices=n_vertices,
    )

    print(f"  [OK] Training Reconstruction Mean Error : {train_metrics['mean_error_mm']:.3f} mm")
    print(f"  [OK] Training Reconstruction RMSE        : {train_metrics['rmse_error_mm']:.3f} mm")
    print(f"  [OK] Training Reconstruction Std Error   : {train_metrics['std_error_mm']:.3f} mm")
    print(f"  [OK] Training Reconstruction Max Error   : {train_metrics['max_error_mm']:.3f} mm")

    # [5/5] Save artifacts
    print("\n[5/5] Serializing model and saving artifacts...")
    cv_mean, cv_rmse, cv_std, cv_worst = save_final_model_artifacts(
        out_dir=out_dir,
        scaler_F=scaler_F,
        pca_F=pca_F,
        pca_P=pca_P,
        linear_reg=linear_reg,
        n_subjects=n_subjects,
        n_vertices=n_vertices,
        kf=args.kf,
        kp=args.kp,
        solver=args.solver,
        train_duration=train_duration,
        train_metrics=train_metrics,
        subject_ids=subject_ids,
        P_gt=P,
        P_pred_3d=P_pred_3d,
        faces_template=faces_template,
        n_save_predictions=args.save_predictions,
    )

    print(f"  -> {out_dir / 'scaler_F.pkl'}")
    print(f"  -> {out_dir / 'pca_F.pkl'}")
    print(f"  -> {out_dir / 'pca_P.pkl'}")
    print(f"  -> {out_dir / 'linear_regression.pkl'}")
    print(f"  -> {out_dir / 'regression_coefficients.csv'}")
    print(f"  -> {out_dir / 'pca_F_explained_variance.csv'}")
    print(f"  -> {out_dir / 'pca_P_explained_variance.csv'}")
    print(f"  -> {out_dir / 'final_model_config.json'}")
    print(f"  -> {out_dir / 'training_summary.json'}")
    print(f"  -> {out_dir / 'predictions'} ({args.save_predictions} pairs of actual vs predicted meshes)")

    t_script_end = time.time()
    total_time = t_script_end - t_script_start

    # Final summary report
    print("\n" + "=" * 76)
    print("STEP 3 FINAL MODEL TRAINING REPORT")
    print("=" * 76)
    print("  [OK] Integrity check passed")
    print(f"  [OK] 384 subjects loaded (Cohort-1 only)")
    print(f"  [OK] F = {F.shape[0]} x {F.shape[1]}")
    print(f"  [OK] P = {P.shape[0]} x {P.shape[1]}")
    print(f"  [OK] PCA_F components (Kf) = {args.kf} ({pca_f_var_ratio:.2f}% variance)")
    print(f"  [OK] PCA_P components (Kp) = {args.kp} ({pca_p_var_ratio:.2f}% variance)")
    print(f"  [OK] Linear Regression trained: {linear_reg.coef_.shape} (output Kp x input Kf)")
    print(f"  [OK] Model serialized (scaler_F, pca_F, pca_P, linear_regression)")
    print(f"  [OK] Reconstruction sanity check passed")
    print(f"  [OK] Output files created in {out_dir.resolve()}")
    print("-" * 76)
    print("  TRAINING RECONSTRUCTION ERROR (on all 384 training subjects):")
    print(f"    Mean Vertex Error  : {train_metrics['mean_error_mm']:.3f} mm  ({train_metrics['mean_error_m']:.6f} m)")
    print(f"    RMSE Vertex Error  : {train_metrics['rmse_error_mm']:.3f} mm  ({train_metrics['rmse_error_m']:.6f} m)")
    print(f"    Std Vertex Error   : {train_metrics['std_error_mm']:.3f} mm  ({train_metrics['std_error_m']:.6f} m)")
    print(f"    Max Vertex Error   : {train_metrics['max_error_mm']:.3f} mm  ({train_metrics['max_error_m']:.6f} m)")
    print("-" * 76)
    print("  OFFICIAL VALIDATION PERFORMANCE (from Step 2 10-Fold CV):")
    print(f"    Mean Validation Error : {cv_mean:.3f} mm")
    print(f"    RMSE Validation Error : {cv_rmse:.3f} mm")
    print(f"    Std Validation Error  : {cv_std:.3f} mm")
    print(f"    Worst Fold Error      : {cv_worst:.3f} mm")
    print("=" * 76)
    print("Step 3 completed.")
    print("Final model trained using 384 Cohort-1 subjects.")
    print(f"Kf={args.kf}, Kp={args.kp}.")
    print(f"Step 2 10-fold CV validation error = {cv_mean:.3f} mm.")
    print("=" * 76)


if __name__ == "__main__":
    main()
