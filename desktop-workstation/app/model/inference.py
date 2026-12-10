"""
Inference engine and asynchronous QThread worker for AI Pelvis Prediction.
Supports dynamic loading of ROI models for 3-38 feature points.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import time
import numpy as np
from PySide6.QtCore import QThread, Signal

from app.model.model_loader import ModelContainer, ModelLoader
from app.model.preprocessing import prepare_input, PreprocessingError
from app.model.postprocessing import postprocess_mesh, PostprocessingError


@dataclass
class PredictionResult:
    """Encapsulates the complete result of AI pelvis reconstruction."""
    vertices_m: np.ndarray             # (17851, 3) in meters
    vertices_mm: np.ndarray            # (17851, 3) in millimeters
    faces: np.ndarray                  # (35734, 3) triangular face indices
    preprocessing_ms: float
    inference_ms: float
    postprocessing_ms: float
    total_ms: float
    kf: object
    kp: object
    num_points_input: int = 38
    num_points_used: int = 38


def run_inference_pipeline(
    raw_vector_meters: np.ndarray,
    model: Optional[ModelContainer] = None,
) -> PredictionResult:
    """
    Executes the end-to-end frozen statistical shape reconstruction pipeline:
    1. Determines point count from raw_vector_meters and loads optimal ROI model.
    2. Aligns input points to statistical template frame via SVD Procrustes.
    3. Infers all 7 ROI regions via Ridge regression and inverse PCA.
    4. Assembles complete 17,851-vertex mesh and transforms back to patient space.
    """
    t0 = time.perf_counter()

    num_input_pts = len(raw_vector_meters) // 3

    # Dynamic model loading based on number of points
    if model is not None and getattr(model, "is_roi_mode", False) and model.num_features == num_input_pts:
        active_model = model
        best_n = model.best_n
    else:
        best_n, active_model = ModelLoader.get_roi_model(num_input_pts)

    # Use first best_n points if input has more points than model expects
    used_vector = raw_vector_meters[:best_n * 3]

    # Step 1: Preprocessing with optimal orientation alignment
    f_norm, F_aligned_vector, R_align, t_align, M_orient = prepare_input(
        raw_vector_meters=used_vector,
        model=active_model,
    )
    t1 = time.perf_counter()

    # Step 2: Prediction
    if getattr(active_model, "per_roi_model", None) is not None:
        P_pred_raw = active_model.per_roi_model.predict_aligned(F_aligned_vector).reshape(1, -1)
    elif getattr(active_model, "is_roi_mode", False):
        Full_pred = np.zeros((active_model.output_vertices, 3), dtype=np.float32)
        artifacts = active_model.artifacts
        assembly_rois = list(active_model.assembly_indices.keys())

        for name in assembly_rois:
            W = artifacts[f"{name}_W"]
            intercept = artifacts[f"{name}_intercept"]
            scaler_param_Y_mean = artifacts[f"{name}_scaler_param_Y_mean"]
            scaler_param_Y_scale = artifacts[f"{name}_scaler_param_Y_scale"]
            pca_Y_components = artifacts[f"{name}_pca_Y_components"]
            pca_Y_mean = artifacts[f"{name}_pca_Y_mean"]
            scaler_Y_mean = artifacts[f"{name}_scaler_Y_mean"]
            scaler_Y_scale = artifacts[f"{name}_scaler_Y_scale"]

            p_norm = f_norm @ W + intercept
            p = p_norm * scaler_param_Y_scale + scaler_param_Y_mean
            r_s = p @ pca_Y_components + pca_Y_mean
            r = r_s * scaler_Y_scale + scaler_Y_mean

            count = active_model.assembly_counts[name]
            Full_pred[active_model.assembly_indices[name]] = r.reshape(count, 3)

        P_pred_raw = Full_pred.reshape(1, -1)
    else:
        # Legacy fallback
        rho_pred = active_model.regression.predict(f_norm)
        P_pred_raw = active_model.pca_p.inverse_transform(rho_pred)

    t2 = time.perf_counter()

    # Step 3: Postprocessing
    verts_m, verts_mm = postprocess_mesh(
        P_pred_raw=P_pred_raw,
        R_align=R_align,
        t_align=t_align,
        M_orient=M_orient,
    )
    t3 = time.perf_counter()

    prep_ms = (t1 - t0) * 1000.0
    inf_ms = (t2 - t1) * 1000.0
    post_ms = (t3 - t2) * 1000.0
    total_ms = (t3 - t0) * 1000.0

    return PredictionResult(
        vertices_m=verts_m,
        vertices_mm=verts_mm,
        faces=active_model.faces,
        preprocessing_ms=prep_ms,
        inference_ms=inf_ms,
        postprocessing_ms=post_ms,
        total_ms=total_ms,
        kf=active_model.kf,
        kp=active_model.kp,
        num_points_input=num_input_pts,
        num_points_used=best_n,
    )


class InferenceWorker(QThread):
    """Asynchronous worker executing inference without blocking the UI thread."""

    started_inference = Signal()
    finished_inference = Signal(object)   # PredictionResult
    failed_inference = Signal(str)        # Error message

    def __init__(
        self,
        raw_vector_meters: np.ndarray,
        model: Optional[ModelContainer] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.raw_vector = raw_vector_meters
        self.model = model

    def run(self) -> None:
        self.started_inference.emit()
        try:
            result = run_inference_pipeline(self.raw_vector, self.model)
            self.finished_inference.emit(result)
        except Exception as e:
            self.failed_inference.emit(str(e))
