"""
Configuration and constants for Pelvis Reconstruction Medical Workstation.
"""

from pathlib import Path
import sys

# Application info
APP_NAME = "Pelvis Reconstruction Medical Workstation"
APP_VERSION = "2.0.0"

# Determine resources directory robustly (supports source and PyInstaller frozen modes)
if getattr(sys, "frozen", False):
    exe_dir = Path(sys.executable).resolve().parent
    candidates = [
        exe_dir / "_internal" / "resources",
        exe_dir / "resources",
        Path(getattr(sys, "_MEIPASS", "")) / "resources" if hasattr(sys, "_MEIPASS") else None,
        Path(__file__).resolve().parent.parent / "resources",
    ]
    RESOURCES_DIR = next((Path(c) for c in candidates if c and Path(c).is_dir()), Path.cwd() / "resources")
    ROOT_DIR = exe_dir
    APP_DIR = exe_dir
else:
    APP_DIR = Path(__file__).resolve().parent
    ROOT_DIR = APP_DIR.parent
    RESOURCES_DIR = ROOT_DIR / "resources"

TEMPLATE_DIR = RESOURCES_DIR / "template"
MODELS_DIR = RESOURCES_DIR / "models" / "final_model"
ROI_MODELS_DIR = ROOT_DIR.parent / "training-roi" / "Data" / "NewRun2" / "FinalModels_PerROI_v1"
LOCAL_ROI_MODELS_DIR = RESOURCES_DIR / "models" / "per_roi_models"

# Fallback directories in case external reference is required
_pelvis_control_dir = ROOT_DIR.parent / "vr-backend"
if not _pelvis_control_dir.is_dir():
    _pelvis_control_dir = ROOT_DIR.parent / "App"

EXTERNAL_MODELS_DIR = _pelvis_control_dir / "models" / "final_model"
EXTERNAL_ROI_MODELS_DIR = _pelvis_control_dir / "models" / "roi_models"
EXTERNAL_TEMPLATE_DIR = ROOT_DIR.parent / "GUI_Unity_MedicalVolume" / "Assets" / "Template"
EXTERNAL_FACES_FILE = _pelvis_control_dir / "models" / "template_faces.npy"

# Template file paths
TEMPLATE_MESH_FILE = TEMPLATE_DIR / "TempPelvisBoneMesh.obj"
TEMPLATE_POINTS_FILE = TEMPLATE_DIR / "TemplatePelvisPoints.json"
TEMPLATE_FACES_FILE = TEMPLATE_DIR / "template_faces.npy"

# ROI Assembly indices
ROI_ASSEMBLY_INDICES_FILE = RESOURCES_DIR / "models" / "roi_assembly_indices.npz"
EXTERNAL_ROI_ASSEMBLY_INDICES_FILE = _pelvis_control_dir / "models" / "roi_assembly_indices.npz"

# Model artifact files (legacy)
MODEL_CONFIG_FILE = "final_model_config.json"
SCALER_FILE = "scaler_F.pkl"
PCA_F_FILE = "pca_F.pkl"
LINEAR_REG_FILE = "linear_regression.pkl"
PCA_P_FILE = "pca_P.pkl"

# Landmark and mesh specifications
MIN_PREDICTION_POINTS = 3
TOTAL_LANDMARK_POINTS = 38
MAX_LANDMARK_POINTS = 38
FEATURE_VECTOR_DIM = 114  # 38 * 3
EXPECTED_MESH_VERTICES = 17851
EXPECTED_MESH_COORDS = 53553  # 17851 * 3
EXPECTED_MESH_FACES = 35734

# 21 Cumulative Feature-Point Strategies trained in Phase 2/3
AVAILABLE_STRATEGIES = [
    3, 4, 5, 6, 7, 9, 11, 13, 15, 17,
    19, 21, 23, 24, 26, 28, 30, 32, 34, 36, 38
]
DEFAULT_TARGET_POINTS = 15

# UI-only empirical result table omitted from the method source release.


# Viewport colors (RGB float tuples 0.0 - 1.0)
COLOR_AXIAL = (0.88, 0.25, 0.25)       # Red
COLOR_CORONAL = (0.25, 0.75, 0.38)     # Green
COLOR_SAGITTAL = (0.88, 0.69, 0.19)    # Yellow / Amber
COLOR_3D_VIEW = (0.19, 0.69, 0.88)     # Cyan / Blue

# Landmark display colors (RGB float tuples)
COLOR_LANDMARK_PENDING = (0.50, 0.50, 0.50)   # Dim Gray
COLOR_LANDMARK_SELECTED = (0.12, 0.90, 0.32)  # Bold Vivid Emerald Green
COLOR_LANDMARK_ACTIVE = (1.00, 0.88, 0.00)    # Saturated Vivid Yellow (does not wash out white under 3D lighting)
COLOR_LANDMARK_TEMPLATE = (0.08, 0.60, 1.00)  # High-contrast Bold Electric Blue against ivory bone

# 3D Bone Rendering Material Color (Medical warm ivory)
COLOR_BONE_IVORY = (0.92, 0.88, 0.78)
COLOR_PREDICTED_PELVIS = (0.90, 0.86, 0.75)

# Coordinate conversion factor
MM_TO_M = 0.001
M_TO_MM = 1000.0
