"""
Pelvis Prediction Inference API
===============================
Provides the primary high-level interface for real-time patient-specific 3D pelvis
reconstruction in the Windows GUI and VR surgical planning environments.

Usage:
------
    from Inference import load_model

    # Load frozen model
    model = load_model("N38")

    # Predict from array or file
    result = model.predict(feature_coords)
    # or: result = model.predict_from_feature_file("patient_landmarks.pp")

    # Export predicted 3D mesh
    result.export_ply("patient_predicted_pelvis.ply")
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from .model_loader import LoadedModel, load_production_model
from .preprocessing import load_features_from_file, validate_feature_input
from .reconstruction import reconstruct_full_pelvis_and_rois
from .roi_assembly import export_mesh_ply, export_mesh_stl


@dataclass
class PredictionResult:
    """Holds the 3D reconstruction output, ROI sub-meshes, and inference telemetry."""
    vertices: np.ndarray             # (17851, 3) full pelvis vertices
    faces: np.ndarray                # (35734, 3) template mesh triangular faces
    roi_predictions: dict[str, np.ndarray]  # per-ROI 3D vertex arrays
    strategy: str                    # e.g. "N38"
    num_features: int                # e.g. 38
    kf: int                          # feature PCA dimension
    kp: int                          # structure PCA dimension
    inference_time_ms: float         # execution time in milliseconds
    metadata: dict[str, Any]         # additional strategy metadata

    def export_stl(self, output_path: str | Path) -> Path:
        """Exports the full predicted pelvis mesh to a standard binary STL file."""
        return export_mesh_stl(self.vertices, self.faces, output_path)

    def export_ply(self, output_path: str | Path, as_binary: bool = True) -> Path:
        """Exports the full predicted pelvis mesh to a standard PLY file."""
        return export_mesh_ply(self.vertices, self.faces, output_path, as_binary=as_binary)

    def to_trimesh(self) -> trimesh.Trimesh:
        """Returns a trimesh.Trimesh object for direct rendering or collision checks."""
        return trimesh.Trimesh(vertices=self.vertices, faces=self.faces, process=False)


class PelvisPredictionModel:
    """Production ROI-SSR Prediction Model Wrapper."""

    def __init__(self, loaded_model: LoadedModel):
        self._model = loaded_model

    @property
    def strategy(self) -> str:
        return self._model.strategy_name

    @property
    def num_features(self) -> int:
        return self._model.num_features

    @property
    def kf(self) -> int:
        return self._model.kf

    @property
    def kp(self) -> int:
        return self._model.kp

    @property
    def feature_ids(self) -> list[int]:
        return self._model.feature_ids

    @property
    def assembly_rois(self) -> list[str]:
        return self._model.assembly_rois

    def predict(
        self,
        feature_points: np.ndarray | list,
        provided_ids: list[int] | None = None,
    ) -> PredictionResult:
        """
        Executes real-time 3D pelvis reconstruction from landmark coordinates.

        Parameters:
            feature_points: (N, 3) or (N*3,) landmark coordinates
            provided_ids: Optional list of landmark IDs to ensure correct ordering

        Returns:
            PredictionResult containing the 17,851-vertex mesh and ROI sub-structures.
        """
        t0 = time.perf_counter()

        # 1. Feature validation & dimension check
        F_flat = validate_feature_input(
            features=feature_points,
            expected_points=self.num_features,
            expected_ids=self.feature_ids,
            provided_ids=provided_ids,
        )

        # 2. Ultra-Fast Reconstruct full pelvis and sliced ROIs
        full_vertices, roi_preds = reconstruct_full_pelvis_and_rois(F_flat, self._model)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return PredictionResult(
            vertices=full_vertices,
            faces=self._model.faces,
            roi_predictions=roi_preds,
            strategy=self.strategy,
            num_features=self.num_features,
            kf=self.kf,
            kp=self.kp,
            inference_time_ms=elapsed_ms,
            metadata=self._model.metadata,
        )

    def predict_from_feature_file(self, file_path: str | Path) -> PredictionResult:
        """
        Loads landmark points from a file (.csv, .txt, .pp) and performs prediction.
        """
        feats = load_features_from_file(file_path)
        return self.predict(feats)


def load_model(strategy: str = "N38", prod_root: str | Path | None = None) -> PelvisPredictionModel:
    """
    Factory function to load and cache a production PelvisPredictionModel.

    Parameters:
        strategy: e.g. "N38", "N30", "N15" (case-insensitive)
        prod_root: Optional custom directory path to ProductionModel/

    Returns:
        Instantiated PelvisPredictionModel ready for inference.
    """
    loaded = load_production_model(strategy=strategy, prod_root=prod_root)
    return PelvisPredictionModel(loaded)


def export_prediction(prediction: PredictionResult, output_path: str | Path, as_binary: bool = True) -> Path:
    """Convenience function to export a PredictionResult to STL or PLY."""
    out_p = Path(output_path)
    if out_p.suffix.lower() == ".stl":
        return prediction.export_stl(output_path)
    return prediction.export_ply(output_path, as_binary=as_binary)
