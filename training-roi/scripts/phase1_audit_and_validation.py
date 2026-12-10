"""
Phase 1: Repository Audit and Data Preparation Script for ROI_FeatureToPelvis
=============================================================================

This script performs non-destructive verification of:
1. Dataset integrity across all 484 subjects (PersonalizedStructures, ProcessedPelvicBones)
2. Feature-point definitions and the 21 cumulative strategies (N = 3..38)
3. ROI template definitions, vertex counts, disjoint partition, and assembly logic
4. Reproducible 10-fold cross-validation split generation (KFold, random_state=42)
5. Exact Kf and Kp mathematical bounds per strategy and ROI
6. Output directory preparation and computational feasibility analysis

Safe to run repeatedly. Does NOT modify the original raw dataset.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from sklearn.model_selection import KFold


def audit_dataset(roi_data_dir: Path) -> dict:
    """Verify SubjectIDs.txt, PersonalizedStructures, and ProcessedPelvicBones."""
    subj_file = roi_data_dir / "SubjectIDs.txt"
    with open(subj_file, "r", encoding="utf-8") as f:
        subject_ids = [line.strip() for line in f if line.strip()]

    n_subjects = len(subject_ids)
    n_unique = len(set(subject_ids))

    per_dir = roi_data_dir / "PersonalizedStructures"
    proc_dir = roi_data_dir / "ProcessedPelvicBones"
    norm_dir = roi_data_dir / "NormalizedStructures"

    per_files = set(os.listdir(per_dir)) if per_dir.exists() else set()
    proc_files = set(os.listdir(proc_dir)) if proc_dir.exists() else set()
    norm_files = set(os.listdir(norm_dir)) if norm_dir.exists() else set()

    missing_per = [s for s in subject_ids if f"{s}-PersonalizedPelvisBoneMuscleMesh.ply" not in per_files]
    missing_proc_mesh = [s for s in subject_ids if f"{s}-PelvisBoneMesh.ply" not in proc_files]
    missing_proc_pp = [s for s in subject_ids if f"{s}-PelvisBoneMesh_picked_points.pp" not in proc_files]
    missing_norm = [s for s in subject_ids if f"{s}-NormalizedPelvicBoneMuscle.ply" not in norm_files]

    return {
        "total_subjects": n_subjects,
        "unique_subjects": n_unique,
        "subject_ids": subject_ids,
        "personalized_found": n_subjects - len(missing_per),
        "missing_personalized": missing_per,
        "processed_mesh_found": n_subjects - len(missing_proc_mesh),
        "missing_processed_mesh": missing_proc_mesh,
        "processed_pp_found": n_subjects - len(missing_proc_pp),
        "missing_processed_pp": missing_proc_pp,
        "normalized_existing": n_subjects - len(missing_norm),
        "missing_normalized": missing_norm,
    }


def audit_features_and_strategies(roi_data_dir: Path) -> dict:
    """Audit AllFeaturePoints.pp and FeatureSelectionIndexStrategies.txt."""
    import xml.etree.ElementTree as ET

    pp_file = roi_data_dir / "Template" / "PelvisBonesMuscles" / "FeatureSelectionProtocol" / "AllFeaturePoints.pp"
    strat_file = roi_data_dir / "Template" / "PelvisBonesMuscles" / "FeatureSelectionProtocol" / "FeatureSelectionIndexStrategies.txt"

    tree = ET.parse(pp_file)
    root = tree.getroot()
    points = []
    for elem in root.findall(".//point"):
        points.append([float(elem.get("x")), float(elem.get("y")), float(elem.get("z"))])
    points = np.array(points)

    with open(strat_file, "r", encoding="utf-8") as f:
        strat_lines = [l.strip() for l in f if l.strip()]

    expected_counts = [3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 19, 21, 23, 24, 26, 28, 30, 32, 34, 36, 38]
    strategies = []
    prev_indices = set()
    cumulative_valid = True

    for idx, line in enumerate(strat_lines):
        indices = [int(x.strip()) for x in line.split(",") if x.strip()]
        n_pts = len(indices)
        is_cumulative = prev_indices.issubset(set(indices))
        if not is_cumulative:
            cumulative_valid = False
        prev_indices = set(indices)

        strategies.append({
            "strategy_index": idx,
            "num_points": n_pts,
            "expected_points": expected_counts[idx] if idx < len(expected_counts) else None,
            "match_expected": (n_pts == expected_counts[idx]) if idx < len(expected_counts) else False,
            "kf_max": n_pts * 3,
            "indices": indices,
        })

    return {
        "num_template_feature_points": len(points),
        "num_strategies": len(strategies),
        "all_counts_match_expected": all(s["match_expected"] for s in strategies) and len(strategies) == len(expected_counts),
        "strategies_strictly_cumulative": cumulative_valid,
        "strategies": strategies,
        "total_kf_combinations": sum(s["kf_max"] for s in strategies),
    }


def audit_rois(roi_data_dir: Path) -> dict:
    """Audit ROI definitions, vertex counts, and assembly partition."""
    tmpl_dir = roi_data_dir / "Template" / "PelvisBonesMuscles"
    bm_mesh = trimesh.load(str(tmpl_dir / "TempPelvisBoneMuscles.ply"), process=False)
    kdtree = cKDTree(bm_mesh.vertices)

    roi_files = {
        "PelvicMuscle": "TempPelvisMuscles.ply",
        "PelvicBone": "TempPelvisBoneMesh.ply",
        "WithoutJointPelvicBone": "TempPelvisBoneMeshWithOutJoints.ply",
        "LeftIliumBone": "TempPelvisBoneMesh_LeftIlium.ply",
        "RightIliumBone": "TempPelvisBoneMesh_RightIlium.ply",
        "SacrumBone": "TempPelvisBoneMesh_Sacrum.ply",
        "LeftSacroiliacJoint": "TempPelvisBoneMesh_LeftSacroiliacJoint.ply",
        "RightSacroiliacJoint": "TempPelvisBoneMesh_RightSacroiliacJoint.ply",
        "PubicJoint": "TempPelvisBoneMesh_PubicJoint.ply",
    }

    roi_stats = {}
    roi_indices = {}
    for name, fname in roi_files.items():
        m = trimesh.load(str(tmpl_dir / fname), process=False)
        dists, idxs = kdtree.query(m.vertices)
        roi_indices[name] = idxs
        roi_stats[name] = {
            "file": fname,
            "vertices": len(m.vertices),
            "coords": len(m.vertices) * 3,
            "max_distance_to_bm": float(dists.max()),
        }

    # Assembly verification (7 disjoint sub-meshes)
    assembly_rois = [
        "PelvicMuscle", "LeftIliumBone", "RightIliumBone", "SacrumBone",
        "LeftSacroiliacJoint", "RightSacroiliacJoint", "PubicJoint"
    ]
    all_assembly_idxs = np.concatenate([roi_indices[r] for r in assembly_rois])
    unique_assembly_idxs = np.unique(all_assembly_idxs)

    is_exact_partition = (
        len(all_assembly_idxs) == len(bm_mesh.vertices)
        and len(unique_assembly_idxs) == len(bm_mesh.vertices)
    )

    return {
        "full_mesh_vertices": len(bm_mesh.vertices),
        "full_mesh_faces": len(bm_mesh.faces),
        "full_mesh_coords": len(bm_mesh.vertices) * 3,
        "rois": roi_stats,
        "assembly_rois": assembly_rois,
        "assembly_total_vertices": len(all_assembly_idxs),
        "assembly_unique_vertices": len(unique_assembly_idxs),
        "is_exact_disjoint_partition": is_exact_partition,
    }


def create_and_verify_10fold_splits(
    subject_ids: list[str],
    splits_dir: Path,
    random_state: int = 42
) -> dict:
    """Create reproducible 10-fold splits following training-global conventions."""
    splits_dir.mkdir(parents=True, exist_ok=True)

    kf = KFold(n_splits=10, shuffle=True, random_state=random_state)
    folds_info = []
    val_seen = set()

    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(subject_ids)):
        tr_ids = [subject_ids[i] for i in tr_idx]
        val_ids = [subject_ids[i] for i in val_idx]

        # Check disjointness
        overlap = set(tr_ids).intersection(set(val_ids))
        assert len(overlap) == 0, f"Fold {fold_idx} has train/val overlap!"

        # Save files
        tr_file = splits_dir / f"TrainIDs_Fold_{fold_idx}.txt"
        val_file = splits_dir / f"ValidIDs_Fold_{fold_idx}.txt"

        with open(tr_file, "w", encoding="utf-8") as f:
            f.write("\n".join(tr_ids) + "\n")
        with open(val_file, "w", encoding="utf-8") as f:
            f.write("\n".join(val_ids) + "\n")

        val_seen.update(val_ids)
        folds_info.append({
            "fold": fold_idx,
            "num_train": len(tr_ids),
            "num_val": len(val_ids),
            "train_file": tr_file.name,
            "valid_file": val_file.name,
        })

    all_subjects_covered = (val_seen == set(subject_ids))
    total_val_count = sum(f["num_val"] for f in folds_info)
    each_subject_once = (total_val_count == len(subject_ids)) and all_subjects_covered

    min_train = min(f["num_train"] for f in folds_info)
    max_train = max(f["num_train"] for f in folds_info)

    return {
        "random_state": random_state,
        "num_folds": 10,
        "splits_dir": str(splits_dir),
        "min_train_subjects": min_train,
        "max_train_subjects": max_train,
        "max_valid_kp_limit": min_train - 1,
        "all_subjects_in_val_exactly_once": each_subject_once,
        "folds": folds_info,
    }


def main():
    repo_root = Path(__file__).resolve().parents[2]
    roi_data_dir = repo_root / "training-baseline" / "Data"
    new_train_dir = repo_root / "training-roi"
    splits_dir = new_train_dir / "Data" / "NewRun2" / "CrossValidation" / "TrainTestSplits"

    print("=" * 80)
    print("PHASE 1: REPOSITORY AUDIT AND DATA PREPARATION")
    print("=" * 80)

    # 1. Dataset audit
    print("\n[1/5] Auditing Dataset Integrity...")
    ds_audit = audit_dataset(roi_data_dir)
    print(f"  Total subjects in SubjectIDs.txt: {ds_audit['total_subjects']}")
    print(f"  PersonalizedStructures meshes:    {ds_audit['personalized_found']}/{ds_audit['total_subjects']}")
    print(f"  ProcessedPelvicBones meshes:      {ds_audit['processed_mesh_found']}/{ds_audit['total_subjects']}")
    print(f"  ProcessedPelvicBones .pp files:   {ds_audit['processed_pp_found']}/{ds_audit['total_subjects']}")
    print(f"  Existing NormalizedStructures:    {ds_audit['normalized_existing']}/{ds_audit['total_subjects']}")
    if ds_audit['missing_normalized']:
        print(f"  [NOTE] {len(ds_audit['missing_normalized'])} subjects in NormalizedStructures can be normalized from PersonalizedStructures.")

    # 2. Features and strategies audit
    print("\n[2/5] Auditing Features and Cumulative Strategies...")
    feat_audit = audit_features_and_strategies(roi_data_dir)
    print(f"  Template feature points in AllFeaturePoints.pp: {feat_audit['num_template_feature_points']}")
    print(f"  Number of strategies:                           {feat_audit['num_strategies']}")
    print(f"  All strategies match expected point counts:     {feat_audit['all_counts_match_expected']}")
    print(f"  Strategies strictly cumulative:                 {feat_audit['strategies_strictly_cumulative']}")
    print(f"  Total Kf values across all 21 strategies:       {feat_audit['total_kf_combinations']}")

    # 3. ROI audit
    print("\n[3/5] Auditing ROI Definitions and Mesh Assembly...")
    roi_audit = audit_rois(roi_data_dir)
    print(f"  Template full mesh vertices:                    {roi_audit['full_mesh_vertices']:,}")
    print(f"  Template full mesh faces:                       {roi_audit['full_mesh_faces']:,}")
    print(f"  Number of ROIs inspected:                       {len(roi_audit['rois'])}")
    print(f"  Assembly ROIs count:                            {len(roi_audit['assembly_rois'])}")
    print(f"  Assembly forms exact disjoint partition:        {roi_audit['is_exact_disjoint_partition']}")
    for rname in roi_audit['assembly_rois']:
        v = roi_audit['rois'][rname]['vertices']
        print(f"    - {rname:<25}: {v:>5} verts ({v*3:>5} coords)")

    # 4. 10-Fold splits creation and verification
    print("\n[4/5] Generating and Verifying 10-Fold Splits (KFold, seed=42)...")
    split_audit = create_and_verify_10fold_splits(ds_audit["subject_ids"], splits_dir, random_state=42)
    print(f"  Splits generated at:                            {split_audit['splits_dir']}")
    print(f"  Folds created:                                  {split_audit['num_folds']}")
    print(f"  Train subject count range:                      [{split_audit['min_train_subjects']}..{split_audit['max_train_subjects']}]")
    print(f"  Every subject appears in validation exactly 1x: {split_audit['all_subjects_in_val_exactly_once']}")
    print(f"  Theoretical maximum Kp (min_train - 1):         {split_audit['max_valid_kp_limit']}")

    # 5. Computational feasibility and report export
    print("\n[5/5] Calculating Feasibility and Exporting Audit Report...")
    max_kp = split_audit["max_valid_kp_limit"]  # 434
    total_kf_kp_pairs = feat_audit["total_kf_combinations"] * max_kp
    total_evals_10fold = total_kf_kp_pairs * 10
    total_fits_vectorized = feat_audit["total_kf_combinations"] * 10  # with vectorized MultiOutput solve

    feasibility = {
        "max_kp": max_kp,
        "total_kf_across_21_strategies": feat_audit["total_kf_combinations"],
        "total_kf_kp_grid_pairs": total_kf_kp_pairs,
        "total_evaluations_10fold": total_evals_10fold,
        "naive_regressor_fits_7_rois": total_evals_10fold * 7,
        "vectorized_linear_regression_fits_per_roi": total_fits_vectorized,
        "vectorized_linear_regression_fits_7_rois": total_fits_vectorized * 7,
    }

    print(f"  Max valid Kp (consistent across folds):         {max_kp}")
    print(f"  Total (Kf, Kp) pairs across 21 strategies:      {total_kf_kp_pairs:,}")
    print(f"  Total 10-fold evaluations:                      {total_evals_10fold:,}")
    print(f"  Vectorized regressor fits (11,970 x 7 ROIs):    {total_fits_vectorized * 7:,}")

    # Save comprehensive audit report JSON
    audit_summary = {
        "phase": 1,
        "dataset": {
            "total_subjects": ds_audit["total_subjects"],
            "unique_subjects": ds_audit["unique_subjects"],
            "personalized_available": ds_audit["personalized_found"],
            "processed_bones_available": ds_audit["processed_mesh_found"],
            "processed_pp_available": ds_audit["processed_pp_found"],
            "normalized_existing": ds_audit["normalized_existing"],
        },
        "features": {
            "template_feature_count": feat_audit["num_template_feature_points"],
            "num_strategies": feat_audit["num_strategies"],
            "strategies_strictly_cumulative": feat_audit["strategies_strictly_cumulative"],
            "total_kf": feat_audit["total_kf_combinations"],
            "strategies": feat_audit["strategies"],
        },
        "rois": roi_audit,
        "cross_validation": {
            "num_folds": split_audit["num_folds"],
            "random_state": split_audit["random_state"],
            "min_train_subjects": split_audit["min_train_subjects"],
            "max_train_subjects": split_audit["max_train_subjects"],
            "max_valid_kp": split_audit["max_valid_kp_limit"],
            "all_subjects_in_val_exactly_once": split_audit["all_subjects_in_val_exactly_once"],
            "folds": split_audit["folds"],
        },
        "feasibility": feasibility,
    }

    report_path = new_train_dir / "phase1_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print(f"\nAudit complete! Saved detailed JSON report to:\n  {report_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
