"""
Progress Monitor for ROI Feature-to-Pelvis Grid Search
======================================================
Run this script anytime in a terminal to inspect the current training progress:
- Number of completed strategies
- Status of each strategy (Folds completed / 10)
- Best (Kf, Kp) and mean CV error found so far
"""

from __future__ import annotations

import json
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
new_train_root = repo_root / "training-roi"
grid_dir = new_train_root / "Data" / "NewRun2" / "CrossValidation" / "ROIBased" / "StatisticalShapeRegression" / "GridSearch"
best_dir = new_train_root / "Data" / "NewRun2" / "CrossValidation" / "ROIBased" / "StatisticalShapeRegression" / "BestConfig"

strategy_points = [
    3, 4, 5, 6, 7, 9, 11, 13, 15, 17,
    19, 21, 23, 24, 26, 28, 30, 32, 34, 36, 38
]

def main():
    print("=" * 85)
    print("ROI FEATURE-TO-PELVIS: 10-FOLD CV GRID SEARCH PROGRESS MONITOR")
    print("=" * 85)
    print(f"{'Strat':<6}{'N (Pts)':<8}{'Folds Done':<12}{'Status':<14}{'Best Kf*':<10}{'Best Kp*':<10}{'Mean Error (mm)':<18}{'Std Error':<10}")
    print("-" * 85)

    completed_strats = 0
    total_folds_done = 0

    for s_idx, n_pts in enumerate(strategy_points):
        # Count saved folds
        saved_folds = list(grid_dir.glob(f"ValidatingErrors_Strategy_{s_idx}_Fold_*.npz"))
        n_folds = len(saved_folds)
        total_folds_done += n_folds

        json_path = best_dir / f"BestConfig_Strategy_{s_idx}.json"
        if json_path.exists():
            completed_strats += 1
            with open(json_path) as f:
                d = json.load(f)
            status = "COMPLETED"
            kf = str(d.get("best_kf", "-"))
            kp = str(d.get("best_kp", "-"))
            err = f"{d.get('mean_validation_error_mm', 0):.4f}"
            std = f"{d.get('std_validation_error_mm', 0):.4f}"
        else:
            status = f"RUNNING ({n_folds}/10)" if n_folds > 0 else "PENDING"
            kf = "-"
            kp = "-"
            err = "-"
            std = "-"

        print(f"{s_idx:<6}{n_pts:<8}{f'{n_folds}/10':<12}{status:<14}{kf:<10}{kp:<10}{err:<18}{std:<10}")

    print("-" * 85)
    print(f"Overall Progress: {completed_strats}/21 Strategies Completed | {total_folds_done}/210 Folds Saved.")
    print("=" * 85)


if __name__ == "__main__":
    main()
