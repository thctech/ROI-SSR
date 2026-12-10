"""
Step 0: Prepare Corresponded Pelvis Dataset
============================================

This script assembles the dataset required before PCA / Kf-Kp search.

Input
-----
- PersonalizedPelvisBoneMuscleMesh.ply  (17 851 verts, template topology)
- *_picked_points.pp                    (53 anatomical landmarks, XML)
- Template mesh + template landmarks
- FromTemplateToTargetFeatureMapping.csv (cohort reindex permutation)

Output
------
FeatureToPelvis_Training/
  data/
    subject_{sID}/
      features.csv              53 x 3  (x, y, z)
      pelvis_corresponded.ply   17 851 verts, same faces for every subject
  results/
    transforms/{sID}_rigid_transform.csv
    dataset_summary.csv
    dataset_validation.json

Processing (per subject)
------------------------
1. Load personalized mesh   -> assert 17 851 verts, faces == template
2. Load .pp feature points  -> assert 53 points
3. Auto-detect cohort mapping (SVD error test)
4. Compute ONE rigid SVD transform  (rotation + translation, NO scale)
   source = subject mesh verts, target = reference mesh verts
5. Apply SAME rigid transform to mesh AND features
6. Validate: feature-to-surface distance (min / mean / max)
7. Export mesh + features

No PCA, no regression, no Kf/Kp in this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh


# ---------------------------------------------------------------------------
# Utility functions (self-contained, no dependency on SupportingTools.py)
# ---------------------------------------------------------------------------

def read_subject_ids(filepath: str) -> list[str]:
    """Read subject ID list, trying utf-8 first then latin-1."""
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            with open(filepath, "r", encoding=enc) as f:
                ids = [line.strip() for line in f if line.strip()]
            if ids:
                return ids
        except (UnicodeError, UnicodeDecodeError):
            continue
    raise RuntimeError(f"Cannot read subject IDs from {filepath}")


def read_pp_points(filepath: str) -> np.ndarray:
    """Parse MeshLab .pp XML and return (N, 3) float array in document order."""
    tree = ET.parse(filepath)
    root = tree.getroot()
    points = []
    for elem in root.findall(".//point"):
        x = float(elem.get("x"))
        y = float(elem.get("y"))
        z = float(elem.get("z"))
        points.append([x, y, z])
    return np.array(points, dtype=np.float64)


def rigid_svd_transform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Compute rigid transform (rotation + translation, NO scale) that maps
    source points -> target points in a least-squares sense.

    Returns a 4x4 homogeneous transformation matrix.
    """
    src = np.asarray(source, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    src_centroid = src.mean(axis=0)
    tgt_centroid = tgt.mean(axis=0)

    src_centered = src - src_centroid
    tgt_centered = tgt - tgt_centroid

    H = src_centered.T @ tgt_centered
    U, _S, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    # Ensure right-handed (proper rotation, det(R) = +1)
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    t = tgt_centroid - R @ src_centroid

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def apply_rigid_transform(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply 4x4 rigid transform to (N, 3) points."""
    R = T[:3, :3]
    t = T[:3, 3]
    return (R @ points.T).T + t


def alignment_error(template_pts: np.ndarray, target_pts: np.ndarray) -> float:
    """Mean Euclidean distance after rigid SVD alignment."""
    T = rigid_svd_transform(template_pts, target_pts)
    aligned = apply_rigid_transform(template_pts, T)
    return float(np.mean(np.linalg.norm(aligned - target_pts, axis=1)))


def compute_point_to_surface_distances(
    points: np.ndarray, mesh: trimesh.Trimesh
) -> np.ndarray:
    """
    For each point, compute the shortest distance to the mesh surface.
    Returns (N,) array of distances.
    """
    closest_pts, distances, _face_ids = mesh.nearest.on_surface(points)
    return distances


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 0: Prepare corresponded pelvis dataset for PCA"
    )
    parser.add_argument(
        "--roi_project_dir",
        type=str,
        default="../training-baseline",
        help="Path to the ROIFeatureToPelvis project root",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: <script_dir>/data)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "scripts" else Path(__file__).resolve().parent
    roi_dir = Path(args.roi_project_dir)
    if not roi_dir.is_absolute():
        roi_dir = (project_root / roi_dir).resolve()

    if args.output_dir is not None:
        output_root = Path(args.output_dir).resolve()
    else:
        output_root = project_root

    data_out_dir = output_root / "data"
    results_dir = output_root / "results"
    transforms_dir = results_dir / "step1_transforms"

    data_out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    transforms_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Paths into the ROI project
    # -----------------------------------------------------------------------
    data_dir = roi_dir / "Data"
    subject_id_path = data_dir / "SubjectIDs.txt"
    personalized_dir = data_dir / "PersonalizedStructures"
    processed_dir = data_dir / "ProcessedPelvicBones"
    template_dir = data_dir / "Template" / "PelvisBonesMuscles"

    template_mesh_path = template_dir / "TempPelvisBoneMuscles.ply"
    template_pp_path = template_dir / "TempPelvisBoneMesh_picked_points.pp"
    mapping_csv_path = template_dir / "FromTemplateToTargetFeatureMapping.csv"

    # -----------------------------------------------------------------------
    # Step 1: Load & validate global inputs
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("Step 0: Prepare Corresponded Pelvis Dataset")
    print("=" * 70)

    # Subject IDs
    print("\n[1/6] Loading subject IDs ...")
    subject_ids = read_subject_ids(str(subject_id_path))
    num_subjects = len(subject_ids)
    print(f"       Found {num_subjects} subjects")

    # Template mesh
    print("\n[2/6] Loading template mesh ...")
    template_mesh = trimesh.load_mesh(str(template_mesh_path), process=False)
    TEMPLATE_V_COUNT = len(template_mesh.vertices)
    TEMPLATE_F_COUNT = len(template_mesh.faces)
    template_faces = template_mesh.faces.copy()
    print(f"       Template: {TEMPLATE_V_COUNT} vertices, {TEMPLATE_F_COUNT} faces")

    # Template feature points
    print("\n[3/6] Loading template feature points ...")
    template_features = read_pp_points(str(template_pp_path))
    if len(template_features) != 53:
        print(f"  [FATAL] Template has {len(template_features)} feature points, expected 53")
        sys.exit(1)
    print(f"       Template features: {len(template_features)} points")

    # Feature mapping
    print("\n[4/6] Loading cohort feature mapping ...")
    mapping_raw = np.loadtxt(str(mapping_csv_path), delimiter=",", dtype=int)
    feature_mapping = mapping_raw.reshape(-1)
    if len(feature_mapping) != 53:
        print(f"  [FATAL] Feature mapping has {len(feature_mapping)} entries, expected 53")
        sys.exit(1)
    print(f"       Mapping array length: {len(feature_mapping)}")
    is_identity = np.array_equal(feature_mapping, np.arange(53))
    print(f"       Is identity: {is_identity}")

    # -----------------------------------------------------------------------
    # Step 2: Pre-flight check -- verify all files exist
    # -----------------------------------------------------------------------
    print("\n[5/6] Pre-flight file check ...")
    missing_mesh = []
    missing_pp = []
    for sid in subject_ids:
        mesh_path = personalized_dir / f"{sid}-PersonalizedPelvisBoneMuscleMesh.ply"
        pp_path = processed_dir / f"{sid}-PelvisBoneMesh_picked_points.pp"
        if not mesh_path.is_file():
            missing_mesh.append(sid)
        if not pp_path.is_file():
            missing_pp.append(sid)

    if missing_mesh:
        print(f"  [FATAL] Missing personalized meshes: {len(missing_mesh)}")
        for sid in missing_mesh[:10]:
            print(f"           {sid}")
        if len(missing_mesh) > 10:
            print(f"           ... and {len(missing_mesh) - 10} more")
        sys.exit(1)

    if missing_pp:
        print(f"  [FATAL] Missing .pp files: {len(missing_pp)}")
        for sid in missing_pp[:10]:
            print(f"           {sid}")
        if len(missing_pp) > 10:
            print(f"           ... and {len(missing_pp) - 10} more")
        sys.exit(1)

    print(f"       All {num_subjects} subjects have mesh + .pp files [OK]")

    # -----------------------------------------------------------------------
    # Step 3: Prepare reference subject
    # -----------------------------------------------------------------------
    print("\n[6/6] Preparing reference subject ...")
    ref_sid = subject_ids[0]
    ref_mesh_path = personalized_dir / f"{ref_sid}-PersonalizedPelvisBoneMuscleMesh.ply"
    ref_mesh = trimesh.load_mesh(str(ref_mesh_path), process=False)

    # Center reference at origin
    ref_centroid = ref_mesh.vertices.mean(axis=0)
    ref_vertices_centered = ref_mesh.vertices - ref_centroid
    print(f"       Reference subject: {ref_sid}")
    print(f"       Reference centroid: [{ref_centroid[0]:.6f}, {ref_centroid[1]:.6f}, {ref_centroid[2]:.6f}]")
    print(f"       Centered at origin")

    # -----------------------------------------------------------------------
    # Step 4: Process each subject
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Processing subjects ...")
    print("=" * 70)

    summary_rows = []
    errors = []
    t_start = time.time()

    for idx, sid in enumerate(subject_ids):
        # Progress
        pct = (idx + 1) / num_subjects * 100
        print(f"\r  [{idx + 1:4d}/{num_subjects}] ({pct:5.1f}%) Subject {sid:>6s} ...", end="", flush=True)

        row = {
            "subject_id": sid,
            "vertex_count": -1,
            "face_count": -1,
            "feature_count": -1,
            "mapping_used": "",
            "mapping_err_raw": -1.0,
            "mapping_err_mapped": -1.0,
            "feat_surf_dist_min": -1.0,
            "feat_surf_dist_mean": -1.0,
            "feat_surf_dist_max": -1.0,
            "status": "ERROR",
        }

        try:
            # ------ A. Load personalized mesh ------
            mesh_path = personalized_dir / f"{sid}-PersonalizedPelvisBoneMuscleMesh.ply"
            subj_mesh = trimesh.load_mesh(str(mesh_path), process=False)

            v_count = len(subj_mesh.vertices)
            f_count = len(subj_mesh.faces)
            row["vertex_count"] = v_count
            row["face_count"] = f_count

            if v_count != TEMPLATE_V_COUNT:
                raise ValueError(
                    f"Vertex count mismatch: {v_count} vs template {TEMPLATE_V_COUNT}"
                )
            if f_count != TEMPLATE_F_COUNT:
                raise ValueError(
                    f"Face count mismatch: {f_count} vs template {TEMPLATE_F_COUNT}"
                )
            if not np.array_equal(subj_mesh.faces, template_faces):
                raise ValueError("Face topology differs from template")

            # ------ B. Load feature points ------
            pp_path = processed_dir / f"{sid}-PelvisBoneMesh_picked_points.pp"
            raw_features = read_pp_points(str(pp_path))
            row["feature_count"] = len(raw_features)

            if len(raw_features) != 53:
                raise ValueError(
                    f"Feature point count: {len(raw_features)}, expected 53"
                )

            # ------ C. Auto-detect cohort mapping ------
            # Try RAW order
            err_raw = alignment_error(template_features, raw_features)
            # Try MAPPED order
            features_mapped = raw_features[feature_mapping]
            err_mapped = alignment_error(template_features, features_mapped)

            row["mapping_err_raw"] = round(err_raw, 8)
            row["mapping_err_mapped"] = round(err_mapped, 8)

            if err_mapped < err_raw:
                features_ordered = features_mapped
                row["mapping_used"] = "MAPPED"
            else:
                features_ordered = raw_features.copy()
                row["mapping_used"] = "RAW"

            # ------ D. Compute ONE rigid transform ------
            # Align subject mesh to reference (centered at origin)
            T_rigid = rigid_svd_transform(subj_mesh.vertices, ref_vertices_centered)

            # Verify: no scale component
            R = T_rigid[:3, :3]
            det_R = np.linalg.det(R)
            if abs(det_R - 1.0) > 1e-6:
                raise ValueError(
                    f"Rigid transform has det(R)={det_R:.8f}, expected 1.0"
                )

            # ------ E. Apply SAME rigid transform to mesh AND features ------
            normalized_vertices = apply_rigid_transform(subj_mesh.vertices, T_rigid)
            normalized_features = apply_rigid_transform(features_ordered, T_rigid)

            # ------ F. Validate: feature-to-surface distance ------
            normalized_mesh = trimesh.Trimesh(
                vertices=normalized_vertices,
                faces=template_faces,
                process=False,
            )
            feat_surf_dists = compute_point_to_surface_distances(
                normalized_features, normalized_mesh
            )

            row["feat_surf_dist_min"] = round(float(np.min(feat_surf_dists)), 8)
            row["feat_surf_dist_mean"] = round(float(np.mean(feat_surf_dists)), 8)
            row["feat_surf_dist_max"] = round(float(np.max(feat_surf_dists)), 8)

            # ------ G. Save outputs ------
            subj_out_dir = data_out_dir / f"subject_{sid}"
            subj_out_dir.mkdir(parents=True, exist_ok=True)

            # Save corresponded mesh
            out_mesh = trimesh.Trimesh(
                vertices=normalized_vertices,
                faces=template_faces,
                process=False,
            )
            out_mesh.export(str(subj_out_dir / "pelvis_corresponded.ply"), file_type="ply")

            # Save features CSV (header: x,y,z -- 53 rows)
            features_csv_path = subj_out_dir / "features.csv"
            with open(features_csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["x", "y", "z"])
                for pt in normalized_features:
                    writer.writerow([f"{pt[0]:.10f}", f"{pt[1]:.10f}", f"{pt[2]:.10f}"])

            # Save rigid transform matrix
            transform_path = transforms_dir / f"{sid}_rigid_transform.csv"
            np.savetxt(str(transform_path), T_rigid, delimiter=",", fmt="%.12f")

            row["status"] = "OK"

        except Exception as e:
            row["status"] = f"ERROR: {e}"
            errors.append((sid, str(e)))

        summary_rows.append(row)

    elapsed = time.time() - t_start
    print(f"\n\nProcessing complete in {elapsed:.1f}s")

    # -----------------------------------------------------------------------
    # Step 5: Write summary & validation
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Writing reports ...")
    print("=" * 70)

    # dataset_summary.csv
    summary_csv_path = results_dir / "dataset_summary.csv"
    fieldnames = [
        "subject_id",
        "vertex_count",
        "face_count",
        "feature_count",
        "mapping_used",
        "mapping_err_raw",
        "mapping_err_mapped",
        "feat_surf_dist_min",
        "feat_surf_dist_mean",
        "feat_surf_dist_max",
        "status",
    ]
    with open(summary_csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"  dataset_summary.csv  -> {summary_csv_path}")

    # Compute aggregate stats
    ok_rows = [r for r in summary_rows if r["status"] == "OK"]
    err_rows = [r for r in summary_rows if r["status"] != "OK"]

    all_v_counts = set(r["vertex_count"] for r in ok_rows)
    all_f_counts = set(r["feature_count"] for r in ok_rows)
    all_surf_means = [r["feat_surf_dist_mean"] for r in ok_rows]
    all_surf_maxes = [r["feat_surf_dist_max"] for r in ok_rows]
    mapping_counts = {}
    for r in ok_rows:
        m = r["mapping_used"]
        mapping_counts[m] = mapping_counts.get(m, 0) + 1

    uniform_vertices = len(all_v_counts) == 1 and TEMPLATE_V_COUNT in all_v_counts
    uniform_features = len(all_f_counts) == 1 and 53 in all_f_counts
    no_errors = len(err_rows) == 0
    overall_pass = uniform_vertices and uniform_features and no_errors

    # Determine if any feature-to-surface distance is concerning
    feat_dist_warning_threshold = 0.01  # 10mm (coordinates appear to be in meters)
    subjects_with_high_dist = [
        r["subject_id"]
        for r in ok_rows
        if r["feat_surf_dist_max"] > feat_dist_warning_threshold
    ]

    validation = {
        "overall_pass": overall_pass,
        "total_subjects": num_subjects,
        "successful_subjects": len(ok_rows),
        "failed_subjects": len(err_rows),
        "failed_subject_ids": [r["subject_id"] for r in err_rows],
        "template_vertex_count": TEMPLATE_V_COUNT,
        "template_face_count": TEMPLATE_F_COUNT,
        "uniform_vertex_count": uniform_vertices,
        "unique_vertex_counts": sorted(all_v_counts),
        "uniform_feature_count": uniform_features,
        "unique_feature_counts": sorted(all_f_counts),
        "mapping_distribution": mapping_counts,
        "reference_subject_id": ref_sid,
        "feature_to_surface_distance": {
            "global_min": round(min(all_surf_means), 8) if all_surf_means else None,
            "global_mean": round(float(np.mean(all_surf_means)), 8) if all_surf_means else None,
            "global_max_of_means": round(max(all_surf_means), 8) if all_surf_means else None,
            "global_max_of_maxes": round(max(all_surf_maxes), 8) if all_surf_maxes else None,
            "warning_threshold": feat_dist_warning_threshold,
            "subjects_above_threshold": len(subjects_with_high_dist),
            "subject_ids_above_threshold": subjects_with_high_dist[:20],
        },
        "errors": [{"subject_id": sid, "error": msg} for sid, msg in errors],
    }

    validation_json_path = results_dir / "dataset_validation.json"
    with open(validation_json_path, "w") as f:
        json.dump(validation, f, indent=2)
    print(f"  dataset_validation.json -> {validation_json_path}")

    # -----------------------------------------------------------------------
    # Step 6: Print final summary
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("DATASET PREPARATION SUMMARY")
    print("=" * 70)
    print(f"  Total subjects:       {num_subjects}")
    print(f"  Successful:           {len(ok_rows)}")
    print(f"  Failed:               {len(err_rows)}")

    if err_rows:
        print(f"\n  Failed subjects:")
        for r in err_rows[:10]:
            print(f"    {r['subject_id']}: {r['status']}")
        if len(err_rows) > 10:
            print(f"    ... and {len(err_rows) - 10} more")

    print(f"\n  Vertex count:         {TEMPLATE_V_COUNT} (all subjects)" if uniform_vertices else f"\n  Vertex count:         INCONSISTENT {sorted(all_v_counts)}")
    print(f"  Face count:           {TEMPLATE_F_COUNT} (all subjects)")
    print(f"  Feature count:        53 (all subjects)" if uniform_features else f"  Feature count:        INCONSISTENT {sorted(all_f_counts)}")

    print(f"\n  Mapping distribution:")
    for m, c in sorted(mapping_counts.items()):
        print(f"    {m:>7s}: {c} subjects")

    if all_surf_means:
        print(f"\n  Feature-to-surface distance (across all subjects):")
        print(f"    Mean of means:      {float(np.mean(all_surf_means)):.6f}")
        print(f"    Max of means:       {max(all_surf_means):.6f}")
        print(f"    Max of maxes:       {max(all_surf_maxes):.6f}")
        if subjects_with_high_dist:
            print(f"    [WARNING] {len(subjects_with_high_dist)} subjects have max distance > {feat_dist_warning_threshold}")
            for sid in subjects_with_high_dist[:5]:
                print(f"      Subject {sid}")
            if len(subjects_with_high_dist) > 5:
                print(f"      ... and {len(subjects_with_high_dist) - 5} more")
        else:
            print(f"    All subjects below threshold ({feat_dist_warning_threshold}) [OK]")

    print(f"\n  Reference subject:    {ref_sid}")
    print(f"  Output directory:     {data_out_dir}")
    print(f"  Results directory:    {results_dir}")

    status = "PASS [OK]" if overall_pass else "FAIL [FAIL]"
    print(f"\n  {'=' * 40}")
    print(f"  VALIDATION: {status}")
    print(f"  {'=' * 40}")

    if not overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
