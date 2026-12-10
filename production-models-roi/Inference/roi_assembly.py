"""
ROI Assembly & 3D Mesh Export Module
====================================
Stitches individual anatomical ROI predictions into the unified 17,851-vertex
pelvis mesh and handles 3D mesh serialization (PLY, OBJ).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .model_loader import LoadedModel


def assemble_full_pelvis(
    roi_predictions: dict[str, np.ndarray],
    model: LoadedModel,
) -> np.ndarray:
    """
    Assembles the 7 predicted ROI vertex arrays into the unified full pelvis mesh.

    Parameters:
        roi_predictions: dict mapping ROI name -> (V_roi, 3) vertex array
        model: LoadedModel instance containing topology masks

    Returns:
        Full pelvis vertex array of shape (17851, 3) with dtype float32.
    """
    full_vertices = np.zeros((17851, 3), dtype=np.float32)
    assigned_mask = np.zeros(17851, dtype=bool)

    for name in model.assembly_rois:
        if name not in roi_predictions:
            raise KeyError(f"Missing prediction for ROI: '{name}'")

        v_roi = roi_predictions[name]
        idxs = model.roi_indices[name]

        if len(v_roi) != len(idxs):
            raise ValueError(
                f"ROI '{name}' vertex count mismatch: expected {len(idxs)}, received {len(v_roi)}"
            )

        full_vertices[idxs] = v_roi.astype(np.float32)
        assigned_mask[idxs] = True

    # Assert complete disjoint partition
    unassigned = np.sum(~assigned_mask)
    if unassigned > 0:
        raise ValueError(f"Incomplete assembly: {unassigned} vertices remained unassigned!")

    return full_vertices


def export_mesh_stl(
    vertices: np.ndarray,
    faces: np.ndarray,
    output_path: str | Path,
) -> Path:
    """
    Exports vertices and faces to a standard binary STL 3D mesh file.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.export(str(out_p), file_type="stl")
    return out_p


def export_mesh_ply(
    vertices: np.ndarray,
    faces: np.ndarray,
    output_path: str | Path,
    as_binary: bool = True,
) -> Path:
    """
    Exports vertices and faces to a standard PLY 3D mesh file.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.export(str(out_p), file_type="ply", encoding="binary" if as_binary else "ascii")
    return out_p
