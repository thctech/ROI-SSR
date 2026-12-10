"""
AI Model Loader for Pelvis Reconstruction Workstation.
Loads frozen production ROI models (3-38 points) and extracts dynamic hyperparameter dimensions.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import logging
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pelvis_inference import PerROIModel, default_models_directory

from app.config import (
    MODELS_DIR,
    EXTERNAL_MODELS_DIR,
    ROI_MODELS_DIR,
    LOCAL_ROI_MODELS_DIR,
    EXTERNAL_ROI_MODELS_DIR,
    ROI_ASSEMBLY_INDICES_FILE,
    EXTERNAL_ROI_ASSEMBLY_INDICES_FILE,
    TEMPLATE_FACES_FILE,
    EXTERNAL_FACES_FILE,
    MODEL_CONFIG_FILE,
    SCALER_FILE,
    PCA_F_FILE,
    LINEAR_REG_FILE,
    PCA_P_FILE,
    EXPECTED_MESH_VERTICES,
    EXPECTED_MESH_FACES,
    AVAILABLE_STRATEGIES,
    MIN_PREDICTION_POINTS,
    TOTAL_LANDMARK_POINTS,
)

logger = logging.getLogger(__name__)

DEFAULT_ASSEMBLY_ROIS = [
    "PelvicMuscle",
    "LeftIliumBone",
    "RightIliumBone",
    "SacrumBone",
    "LeftSacroiliacJoint",
    "RightSacroiliacJoint",
    "PubicJoint",
]


class ModelLoadError(Exception):
    """Raised when loading model artifacts fails."""
    pass


class ModelContainer:
    """Encapsulates loaded frozen model artifacts (supports both ROI and legacy models)."""

    def __init__(
        self,
        config: Dict[str, Any],
        faces: np.ndarray,
        model_dir: Path,
        # ROI mode fields
        is_roi_mode: bool = True,
        artifacts: Optional[Dict[str, Any]] = None,
        assembly_indices: Optional[Dict[str, np.ndarray]] = None,
        assembly_counts: Optional[Dict[str, int]] = None,
        num_features: int = 38,
        best_n: int = 38,
        # Legacy mode fields
        scaler_f: Any = None,
        pca_f: Any = None,
        regression: Any = None,
        pca_p: Any = None,
    ):
        self.per_roi_model = None
        self.config = config
        self.faces = faces
        self.model_dir = model_dir
        self.is_roi_mode = is_roi_mode

        self.artifacts = artifacts or {}
        self.assembly_indices = assembly_indices or {}
        self.assembly_counts = assembly_counts or {}
        self.num_features = num_features
        self.best_n = best_n

        self.scaler_f = scaler_f
        self.pca_f = pca_f
        self.regression = regression
        self.pca_p = pca_p

        if is_roi_mode and artifacts:
            self.kf = int(config.get("best_kf", artifacts["pca_F_components"].shape[0]))
            self.kp = int(config.get("best_kp", 0))
            self.output_vertices = EXPECTED_MESH_VERTICES
        elif pca_f and pca_p:
            self.kf = int(pca_f.n_components_)
            self.kp = int(pca_p.n_components_)
            self.output_vertices = int(pca_p.components_.shape[1] // 3)
        else:
            self.kf = 0
            self.kp = 0
            self.output_vertices = EXPECTED_MESH_VERTICES

        self.face_count: int = int(faces.shape[0]) if faces is not None else EXPECTED_MESH_FACES


class ModelLoader:
    """Thread-safe loader and cache for AI Pelvis prediction models (3-38 points)."""

    _cached_model: Optional[ModelContainer] = None
    _roi_models_cache: Dict[int, ModelContainer] = {}
    _roi_models_dir: Optional[Path] = None
    _assembly_data: Optional[Dict[str, Any]] = None
    _cached_faces: Optional[np.ndarray] = None

    @classmethod
    def find_roi_models_directory(cls, candidate: Optional[Path] = None) -> Optional[Path]:
        """Locates the directory containing N* strategy folders (N03..N38)."""
        if candidate is None:
            return default_models_directory(Path(__file__).resolve().parents[2])
        candidate = Path(candidate)
        if candidate.is_dir() and any(
            sub.is_dir() and sub.name.startswith("N") and (sub / "model_artifacts.npz").is_file()
            for sub in candidate.iterdir()
        ):
            return candidate
        return None

    @classmethod
    def find_assembly_indices_file(cls) -> Optional[Path]:
        """Locates roi_assembly_indices.npz."""
        candidates = [
            ROI_ASSEMBLY_INDICES_FILE,
            EXTERNAL_ROI_ASSEMBLY_INDICES_FILE,
            Path.cwd() / "resources" / "models" / "roi_assembly_indices.npz",
            Path.cwd() / "vr-backend" / "models" / "roi_assembly_indices.npz",
            Path.cwd().parent / "vr-backend" / "models" / "roi_assembly_indices.npz",
            Path.cwd() / "vr-backend" / "app" / "ai" / "roi_assembly_indices.npz",
        ]
        for c in candidates:
            if c and c.is_file():
                return c
        return None

    @classmethod
    def load_faces(cls) -> np.ndarray:
        """Loads canonical mesh face indices (35,734, 3)."""
        if cls._cached_faces is not None:
            return cls._cached_faces

        candidates = [
            TEMPLATE_FACES_FILE,
            EXTERNAL_FACES_FILE,
            Path.cwd() / "resources" / "template" / "template_faces.npy",
            Path.cwd() / "vr-backend" / "models" / "template_faces.npy",
            Path.cwd().parent / "vr-backend" / "models" / "template_faces.npy",
        ]
        for c in candidates:
            if c and c.is_file():
                cls._cached_faces = np.load(c)
                return cls._cached_faces

        # Fallback empty faces array
        return np.zeros((EXPECTED_MESH_FACES, 3), dtype=np.int32)

    @classmethod
    def get_available_strategies(cls) -> List[int]:
        """Returns sorted list of available feature counts."""
        roi_dir = cls.find_roi_models_directory(cls._roi_models_dir)
        if roi_dir:
            counts = []
            for d in roi_dir.iterdir():
                if d.is_dir() and d.name.startswith("N") and d.name[1:].isdigit():
                    if (d / "model_artifacts.npz").is_file():
                        counts.append(int(d.name[1:]))
            if counts:
                return sorted(counts)
        return list(AVAILABLE_STRATEGIES)

    @classmethod
    def find_best_strategy(cls, num_points: int) -> int:
        """
        Determines the optimal model strategy for the given point count:
        - If exact strategy exists, uses it.
        - Otherwise uses the largest strategy <= num_points (e.g. N=8 -> N=7).
        """
        available = cls.get_available_strategies()
        if not available:
            return 38

        if num_points in available:
            return num_points

        candidates = [k for k in available if k <= num_points]
        if candidates:
            return max(candidates)
        return min(available)

    @classmethod
    def get_roi_model(cls, num_points: int) -> Tuple[int, ModelContainer]:
        """
        Retrieves or dynamically loads the ROI model corresponding to num_points.
        Returns (best_n, ModelContainer).
        """
        best_n = cls.find_best_strategy(num_points)

        if best_n in cls._roi_models_cache:
            return best_n, cls._roi_models_cache[best_n]

        roi_dir = cls.find_roi_models_directory(cls._roi_models_dir)
        if not roi_dir:
            raise ModelLoadError(
                f"ROI models directory not found. Expected folders like N03..N38 under {ROI_MODELS_DIR}."
            )

        model_folder = roi_dir / f"N{best_n:02d}"
        cfg_file = model_folder / "config.json"
        art_file = model_folder / "model_artifacts.npz"

        if not cfg_file.is_file() or not art_file.is_file():
            raise ModelLoadError(f"Missing config.json or model_artifacts.npz in {model_folder}")

        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        if cfg.get('schema') == 'roi_ssr_individual_components_v1':
            core = PerROIModel.load(model_folder)
            container = ModelContainer(cfg, core.faces, model_folder, is_roi_mode=True,
                assembly_indices=core.indices,
                assembly_counts={r:len(v) for r,v in core.indices.items()}, num_features=best_n, best_n=best_n)
            container.per_roi_model = core
            container.kf = {r:c['best_kf'] for r,c in cfg['roi_configurations'].items()}
            container.kp = {r:c['best_kp'] for r,c in cfg['roi_configurations'].items()}
            cls._roi_models_cache[best_n] = container
            return best_n, container

        artifacts = dict(np.load(art_file))

        # Load assembly indices
        if cls._assembly_data is None:
            asm_file = cls.find_assembly_indices_file()
            if not asm_file:
                raise ModelLoadError("Could not find roi_assembly_indices.npz for mesh assembly.")
            raw_asm = np.load(asm_file)
            cls._assembly_data = {
                "indices": {r: raw_asm[f"{r}_indices"] for r in DEFAULT_ASSEMBLY_ROIS},
                "counts": {r: int(raw_asm[f"{r}_count"]) for r in DEFAULT_ASSEMBLY_ROIS},
            }

        faces = cls.load_faces()

        container = ModelContainer(
            config=cfg,
            faces=faces,
            model_dir=model_folder,
            is_roi_mode=True,
            artifacts=artifacts,
            assembly_indices=cls._assembly_data["indices"],
            assembly_counts=cls._assembly_data["counts"],
            num_features=best_n,
            best_n=best_n,
        )

        cls._roi_models_cache[best_n] = container
        logger.info(
            "Loaded ROI Model N=%d (Kf=%d, Kp=%d) from %s",
            best_n, container.kf, container.kp, model_folder
        )
        return best_n, container

    @classmethod
    def load_model(cls, model_dir: Optional[Path] = None) -> ModelContainer:
        """
        Startup loader: checks model directory readiness, preloads default model.
        Supports both ROI multi-models and legacy single model fallback.
        """
        # 1. Try ROI models first
        roi_dir = cls.find_roi_models_directory(model_dir)
        if roi_dir:
            if cls._roi_models_dir != roi_dir:
                cls._roi_models_cache.clear()
            cls._roi_models_dir = roi_dir
            # Preload default N=38 model (or highest available)
            avail = cls.get_available_strategies()
            default_n = max(avail) if avail else 38
            best_n, container = cls.get_roi_model(default_n)
            cls._cached_model = container
            logger.info("Initialized ROI multi-model pipeline (%d strategies available).", len(avail))
            return container

        # 2. Legacy single model fallback
        return cls._load_legacy_model(model_dir)

    @classmethod
    def _load_legacy_model(cls, model_dir: Optional[Path] = None) -> ModelContainer:
        """Fallback loader for legacy single 53-point model."""
        candidates = [
            model_dir,
            MODELS_DIR,
            EXTERNAL_MODELS_DIR,
            Path.cwd() / "resources" / "models" / "final_model",
            Path.cwd() / "vr-backend" / "models" / "final_model",
        ]
        required_files = [MODEL_CONFIG_FILE, SCALER_FILE, PCA_F_FILE, LINEAR_REG_FILE, PCA_P_FILE]
        target_dir = None
        for d in candidates:
            if d and Path(d).is_dir():
                if all((Path(d) / f).is_file() for f in required_files):
                    target_dir = Path(d)
                    break

        if not target_dir:
            raise ModelLoadError("Neither ROI models nor legacy single model could be found.")

        import joblib
        with open(target_dir / MODEL_CONFIG_FILE, "r", encoding="utf-8") as f:
            config = json.load(f)

        scaler = joblib.load(target_dir / SCALER_FILE)
        pca_f = joblib.load(target_dir / PCA_F_FILE)
        reg = joblib.load(target_dir / LINEAR_REG_FILE)
        pca_p = joblib.load(target_dir / PCA_P_FILE)
        faces = cls.load_faces()

        container = ModelContainer(
            config=config,
            faces=faces,
            model_dir=target_dir,
            is_roi_mode=False,
            scaler_f=scaler,
            pca_f=pca_f,
            regression=reg,
            pca_p=pca_p,
        )
        cls._cached_model = container
        return container
