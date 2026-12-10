# ROI-SSR method

Source for ROI-based Feature-to-Pelvis statistical shape regression, including preprocessing, independent feature/structure PCA dimension search, model fitting, ROI reconstruction and assembly.

## Contents

| Directory | Purpose |
| --- | --- |
| `training-baseline/` | Original ROI preprocessing/CV and supporting mesh utilities |
| `training-global/scripts/` | Global reference preparation, Kf/Kp CV search and separate final training |
| `training-roi/scripts/` | ROI Kf/Kp search, split integrity checks, progress and separate model-fitting entry points |
| `training-roi/tests/` | Synthetic per-ROI model unit tests |
| `pelvis_inference/` | Frozen per-ROI inference runtime shared with the apps |
| `production-models-roi/Inference/` | Earlier packaged-model inference API, without its model artifacts |
| `desktop-workstation/app/` | Small support subset: existing configuration and model/alignment modules imported by the ROI model API/trainer; no GUI application |

The scientific model, preprocessing, regression and ROI assembly are preserved. Publication preparation replaces local absolute paths with repository-relative defaults and omits the unused UI table of empirical results. The alignment support subset preserves the existing import paths and preprocessing recipe. Complete application source is in [desktopapp](https://github.com/thctech/desktopapp) and [vr-app](https://github.com/thctech/vr-app).

## Setup

Use Python 3.10/3.11 and install `requirements.txt`. The GUI toolkit is included in the dependency list because the retained model package exposes its existing worker classes.

```powershell
python -m pip install -r requirements.txt
python training-roi/scripts/roi_grid_search.py --help
python training-roi/scripts/run_all_strategies.py --help
# The unchanged roundtrip test uses this ignored scratch directory:
python -c "from pathlib import Path; Path('.internal').mkdir(exist_ok=True)"
python -m unittest discover -s training-roi/tests -p test_per_roi_model.py
```

## Required local assets and boundaries

Patient data, subject lists, anatomical templates, feature/ROI definitions, fold files, checkpoints, model artifacts and experiment results are excluded. External evaluation scripts, comparison plots, reports and manuscripts are also excluded. CV scoring and train/validation processing within the training method remain included.

Provide the original assets at `training-baseline/Data/`, `training-roi/Data/NewRun2/`, and the template/topology/assembly locations referenced under `desktop-workstation/resources/`. Preserve original feature ordering, ROI vertex indices and fold definitions. Workspace defaults in the included entry points resolve relative to this repository; provision the local assets before executing.

Hyperparameter search and final training are separate entry points. No training job is launched by this release. The source upload and synthetic unit tests do not establish completion or reproduction of a full 10-fold experiment; no numerical results are claimed here.

For application inference, provide compatible frozen models separately and set `PELVIS_ROI_MODELS_DIR` in the application environment. The older production API has a different packaged-model format.

Related MRI method: [MRI-to-CT](https://github.com/thctech/MRI-to-CT). Project code retains the existing [MIT license](LICENSE).
