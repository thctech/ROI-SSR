"""
Post-processing and validation for predicted pelvis mesh vertices.
"""

from typing import Optional, Tuple
import numpy as np

from app.config import (
    EXPECTED_MESH_VERTICES,
    EXPECTED_MESH_COORDS,
    M_TO_MM,
)


class PostprocessingError(Exception):
    """Raised when output mesh verification or reconstruction fails."""
    pass


def postprocess_mesh(
    P_pred_raw: np.ndarray,
    R_align: Optional[np.ndarray] = None,
    t_align: Optional[np.ndarray] = None,
    M_orient: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Validates and transforms raw predicted mesh coordinates:
    1. Validates dimensions: (1, 53553) -> (17851, 3)
    2. Validates finite values (No NaN, No Inf)
    3. Inverts Procrustes alignment and coordinate orientation to patient space:
       P_patient = ((P_pred - t) @ R) @ M_orient
    4. Produces vertices in both meters and millimeters.

    Returns:
        (vertices_m, vertices_mm) as (17851, 3) numpy arrays
    """
    flat = np.asarray(P_pred_raw, dtype=np.float64).reshape(-1)
    if len(flat) != EXPECTED_MESH_COORDS:
        raise PostprocessingError(
            f"Expected {EXPECTED_MESH_COORDS} predicted coordinates, got {len(flat)}."
        )

    if not np.all(np.isfinite(flat)):
        raise PostprocessingError("Predicted mesh contains NaN or Inf values.")

    verts_3d_m = flat.reshape(EXPECTED_MESH_VERTICES, 3)

    # Invert Procrustes alignment to restore patient space
    if R_align is not None and t_align is not None:
        # Since aligned = (R @ (source @ M_orient.T).T).T + t
        # (aligned - t) @ R = source @ M_orient.T
        # source = ((aligned - t) @ R) @ M_orient
        verts_patient_m = (verts_3d_m - t_align) @ R_align
        if M_orient is not None:
            verts_patient_m = verts_patient_m @ M_orient
    else:
        verts_patient_m = verts_3d_m

    # Convert to millimeters for VTK patient space visualization
    verts_patient_mm = verts_patient_m * M_TO_MM

    return verts_patient_m, verts_patient_mm
