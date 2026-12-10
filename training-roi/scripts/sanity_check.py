"""
Sanity Check Script for ROI_FeatureToPelvis (Phase 2)
======================================================
Tests:
- Strategy: N = 3 (Strategy 0)
- Fold: 0
- Kf = 1..3
- Kp = 1..10
- All 7 assembly ROIs
- Verification of:
  * Independence of Kf and Kp
  * PCA dimensions and exact mathematical truncation equivalence
  * Regression fitting and predictions
  * Multi-ROI assembly into full 17,851-vertex mesh
  * Validation error computation (mean nearest-neighbor distance)
  * Comparison of optimized vs unoptimized reference implementation on (Kf=2, Kp=5)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

repo_root = Path(__file__).resolve().parents[2]
sys.path.append(str(repo_root / "training-baseline"))
import SupportingTools.SupportingTools as sp


def run_sanity_check():
    print("=" * 80)
    print("PHASE 2 SANITY CHECK: ROI Kf x Kp INDEPENDENT GRID SEARCH")
    print("=" * 80)

    # 1. Paths
    roi_data_dir = repo_root / "training-baseline" / "Data"
    tmpl_dir = roi_data_dir / "Template" / "PelvisBonesMuscles"
    norm_dir = roi_data_dir / "NormalizedStructures"
    splits_dir = repo_root / "training-roi" / "Data" / "NewRun2" / "CrossValidation" / "TrainTestSplits"

    # 2. Load template & ROI definitions
    print("\n[Step 1/5] Loading Template and ROI Topology...")
    tempPelvicBoneMuscle = sp.readMesh(str(tmpl_dir / "TempPelvisBoneMuscles.ply"))
    allPelvicFeatures = sp.readPointsFromPPFile(str(tmpl_dir / "FeatureSelectionProtocol" / "AllFeaturePoints.pp"))
    
    # Strategy 0 (N = 3): landmark indices [0, 1, 2]
    strat_indices = [0, 1, 2]
    tempFeatures = allPelvicFeatures[strat_indices]
    baryCoords, baryIndices = sp.computeBarycentricCoordinates(tempPelvicBoneMuscle, tempFeatures)

    # 7 Assembly ROIs
    assembly_rois = [
        ("PelvicMuscle", "TempPelvisMuscles.ply"),
        ("LeftIliumBone", "TempPelvisBoneMesh_LeftIlium.ply"),
        ("RightIliumBone", "TempPelvisBoneMesh_RightIlium.ply"),
        ("SacrumBone", "TempPelvisBoneMesh_Sacrum.ply"),
        ("LeftSacroiliacJoint", "TempPelvisBoneMesh_LeftSacroiliacJoint.ply"),
        ("RightSacroiliacJoint", "TempPelvisBoneMesh_RightSacroiliacJoint.ply"),
        ("PubicJoint", "TempPelvisBoneMesh_PubicJoint.ply"),
    ]

    roi_indices = {}
    roi_vertex_counts = {}
    kdtree_bm = cKDTree(tempPelvicBoneMuscle.vertices)
    for name, fname in assembly_rois:
        m = trimesh.load(str(tmpl_dir / fname), process=False)
        _, idxs = kdtree_bm.query(m.vertices)
        roi_indices[name] = idxs
        roi_vertex_counts[name] = len(m.vertices)
        print(f"  Loaded ROI: {name:<22} -> {len(m.vertices):>5} vertices")

    # 3. Load Fold 0 data (Cohort 1)
    print("\n[Step 2/5] Loading Cohort-1 Subjects for Fold 0...")
    with open(splits_dir / "TrainIDs_Fold_0.txt", "r") as f:
        train_ids = [line.strip() for line in f if line.strip()]
    with open(splits_dir / "ValidIDs_Fold_0.txt", "r") as f:
        val_ids = [line.strip() for line in f if line.strip()]

    print(f"  Fold 0: Train = {len(train_ids)} subjects, Validation = {len(val_ids)} subjects")

    # Build train and validation arrays
    t0 = time.time()
    F_train = []
    F_val = []
    ROI_train = {name: [] for name, _ in assembly_rois}
    ROI_val = {name: [] for name, _ in assembly_rois}
    Full_val = []

    for sid in train_ids:
        m = sp.readMesh(str(norm_dir / f"{sid}-NormalizedPelvicBoneMuscle.ply"))
        feat = sp.reconstructPointsFromBaryCentric(m, baryCoords, baryIndices).reshape(-1)
        F_train.append(feat)
        for name, _ in assembly_rois:
            ROI_train[name].append(m.vertices[roi_indices[name]].reshape(-1))

    for sid in val_ids:
        m = sp.readMesh(str(norm_dir / f"{sid}-NormalizedPelvicBoneMuscle.ply"))
        feat = sp.reconstructPointsFromBaryCentric(m, baryCoords, baryIndices).reshape(-1)
        F_val.append(feat)
        Full_val.append(m.vertices.copy())
        for name, _ in assembly_rois:
            ROI_val[name].append(m.vertices[roi_indices[name]].reshape(-1))

    F_train = np.array(F_train, dtype=np.float64)
    F_val = np.array(F_val, dtype=np.float64)
    for name, _ in assembly_rois:
        ROI_train[name] = np.array(ROI_train[name], dtype=np.float32)
        ROI_val[name] = np.array(ROI_val[name], dtype=np.float32)
    Full_val = np.array(Full_val, dtype=np.float32)

    print(f"  Dataset loaded in {time.time()-t0:.2f}s.")
    print(f"  Feature Train matrix shape: {F_train.shape} (N_tr x 9)")
    print(f"  Feature Val matrix shape:   {F_val.shape} (N_val x 9)")

    # 4. Reference Unoptimized Calculation for (Kf=2, Kp=5)
    print("\n[Step 3/5] Running Unoptimized Reference Calculation for (Kf=2, Kp=5)...")
    t_ref_start = time.time()
    ref_Kf = 2
    ref_Kp = 5

    # Feature processing
    ref_scaler_f = StandardScaler().fit(F_train)
    F_tr_s = ref_scaler_f.transform(F_train)
    F_val_s = ref_scaler_f.transform(F_val)

    ref_pca_f = PCA(n_components=ref_Kf, random_state=42).fit(F_tr_s)
    f_tr = ref_pca_f.transform(F_tr_s)
    f_val = ref_pca_f.transform(F_val_s)

    ref_scaler_param_f = StandardScaler().fit(f_tr)
    f_tr_norm = ref_scaler_param_f.transform(f_tr)
    f_val_norm = ref_scaler_param_f.transform(f_val)

    ref_roi_preds = {}
    for name, _ in assembly_rois:
        Y_tr = ROI_train[name]
        scaler_y = StandardScaler().fit(Y_tr)
        Y_tr_s = scaler_y.transform(Y_tr)

        pca_y = PCA(n_components=ref_Kp, random_state=42).fit(Y_tr_s)
        p_tr = pca_y.transform(Y_tr_s)

        scaler_param_y = StandardScaler().fit(p_tr)
        p_tr_norm = scaler_param_y.transform(p_tr)

        # Regressor
        reg = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring="neg_mean_squared_error"))
        reg.fit(f_tr_norm, p_tr_norm)

        p_val_norm_pred = reg.predict(f_val_norm)
        p_val_pred = scaler_param_y.inverse_transform(p_val_norm_pred)
        p_val_s_pred = pca_y.inverse_transform(p_val_pred)
        P_val_pred = scaler_y.inverse_transform(p_val_s_pred)
        ref_roi_preds[name] = P_val_pred

    # Assemble and compute reference error
    ref_subject_errors = []
    for v in range(len(val_ids)):
        pred_bm = np.copy(tempPelvicBoneMuscle.vertices)
        for name, _ in assembly_rois:
            pred_bm[roi_indices[name]] = ref_roi_preds[name][v].reshape(-1, 3)
        valid_bm = Full_val[v]
        nearest = sp.estimateNearestPointsFromPoints(pred_bm, valid_bm)
        dists = np.linalg.norm(pred_bm - nearest, axis=1)
        ref_subject_errors.append(np.mean(dists))

    ref_mean_error_mm = float(np.mean(ref_subject_errors)) * 1000.0
    print(f"  Reference Error for (Kf=2, Kp=5): {ref_mean_error_mm:.4f} mm (Computed in {time.time()-t_ref_start:.2f}s)")

    # 5. Optimized Precomputed PCA and Truncated Representation for Sanity Grid
    print("\n[Step 4/5] Running Optimized Calculation across Sanity Grid (Kf=1..3, Kp=1..10)...")
    t_opt_start = time.time()
    max_kf = 3
    max_kp = 10

    # Pre-fit max Feature PCA
    scaler_f_opt = StandardScaler().fit(F_train)
    F_tr_s_opt = scaler_f_opt.transform(F_train)
    F_val_s_opt = scaler_f_opt.transform(F_val)

    pca_f_opt = PCA(n_components=max_kf, random_state=42).fit(F_tr_s_opt)
    f_tr_max = pca_f_opt.transform(F_tr_s_opt)
    f_val_max = pca_f_opt.transform(F_val_s_opt)

    # Pre-fit max Structure PCA and Scalers per ROI
    opt_roi_models = {}
    for name, _ in assembly_rois:
        Y_tr = ROI_train[name]
        scaler_y = StandardScaler().fit(Y_tr)
        Y_tr_s = scaler_y.transform(Y_tr)

        pca_y = PCA(n_components=max_kp, random_state=42).fit(Y_tr_s)
        p_tr_max = pca_y.transform(Y_tr_s)

        scaler_param_y = StandardScaler().fit(p_tr_max)
        p_tr_norm_max = scaler_param_y.transform(p_tr_max)

        opt_roi_models[name] = {
            "scaler_y": scaler_y,
            "pca_y": pca_y,
            "scaler_param_y": scaler_param_y,
            "p_tr_norm_max": p_tr_norm_max,
        }

    # Evaluate all (Kf, Kp) in [1..3] x [1..10]
    grid_results = {}
    for kf in range(1, max_kf + 1):
        f_tr_k = f_tr_max[:, :kf]
        f_val_k = f_val_max[:, :kf]
        param_scaler_f_k = StandardScaler().fit(f_tr_k)
        f_tr_norm_k = param_scaler_f_k.transform(f_tr_k)
        f_val_norm_k = param_scaler_f_k.transform(f_val_k)

        # Fit regressor up to max_kp ONCE per ROI for this Kf
        roi_pred_all_kp = {}
        for name, _ in assembly_rois:
            m_info = opt_roi_models[name]
            reg = MultiOutputRegressor(RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring="neg_mean_squared_error"))
            reg.fit(f_tr_norm_k, m_info["p_tr_norm_max"])

            # Predict max_kp normalized params
            p_val_norm_pred_max = reg.predict(f_val_norm_k)
            roi_pred_all_kp[name] = p_val_norm_pred_max

        # Now for each Kp, evaluate reconstructed mesh
        for kp in range(1, max_kp + 1):
            opt_roi_preds = {}
            for name, _ in assembly_rois:
                m_info = opt_roi_models[name]
                p_norm = roi_pred_all_kp[name][:, :kp]
                p_unnorm = p_norm * m_info["scaler_param_y"].scale_[:kp] + m_info["scaler_param_y"].mean_[:kp]
                p_s = p_unnorm @ m_info["pca_y"].components_[:kp] + m_info["pca_y"].mean_
                P_pred = p_s * m_info["scaler_y"].scale_ + m_info["scaler_y"].mean_
                opt_roi_preds[name] = P_pred

            # Assemble and compute error
            sub_errs = []
            for v in range(len(val_ids)):
                pred_bm = np.copy(tempPelvicBoneMuscle.vertices)
                for name, _ in assembly_rois:
                    pred_bm[roi_indices[name]] = opt_roi_preds[name][v].reshape(-1, 3)
                valid_bm = Full_val[v]
                nearest = sp.estimateNearestPointsFromPoints(pred_bm, valid_bm)
                dists = np.linalg.norm(pred_bm - nearest, axis=1)
                sub_errs.append(np.mean(dists))

            mean_err_mm = float(np.mean(sub_errs)) * 1000.0
            grid_results[(kf, kp)] = mean_err_mm

    opt_at_ref = grid_results[(ref_Kf, ref_Kp)]
    diff_ref_opt = abs(ref_mean_error_mm - opt_at_ref)

    print(f"\n[Step 5/5] Verification of Optimized vs Reference Calculation:")
    print(f"  Reference (Kf=2, Kp=5): {ref_mean_error_mm:.6f} mm")
    print(f"  Optimized (Kf=2, Kp=5): {opt_at_ref:.6f} mm")
    print(f"  Absolute Difference:    {diff_ref_opt:.8e} mm")

    assert diff_ref_opt < 1e-6, f"Difference ({diff_ref_opt}) exceeds numerical tolerance!"
    print("  >>> PASS: Optimized calculation is mathematically identical to reference implementation! <<<")

    print("\nSanity Grid Error Table (Mean Error in mm):")
    hdr = "Kf \\ Kp"
    print(f"{hdr:<8} | " + " | ".join([f"Kp={kp:>2}" for kp in range(1, max_kp + 1)]))
    print("-" * 88)
    for kf in range(1, max_kf + 1):
        row_str = f"Kf={kf:<4} | " + " | ".join([f"{grid_results[(kf, kp)]:>5.3f}" for kp in range(1, max_kp + 1)])
        print(row_str)

    best_pair = min(grid_results.items(), key=lambda x: x[1])
    print(f"\nOptimal configuration in sanity grid: Kf={best_pair[0][0]}, Kp={best_pair[0][1]} with error {best_pair[1]:.4f} mm")
    print(f"Total sanity grid elapsed time: {time.time()-t_opt_start:.2f}s")
    print("=" * 80)
    print("SANITY CHECK COMPLETE AND VERIFIED!")
    print("=" * 80)


if __name__ == "__main__":
    run_sanity_check()
