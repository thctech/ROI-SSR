"""
Batch Runner for ROI Feature-to-Pelvis 10-Fold Grid Search (All 21 Strategies)
==============================================================================
Runs Strategies 0 to 20 (N = 3, 4, 5, ..., 38 feature points).
Features:
- Resumable: automatically skips strategies that already have BestConfig generated.
- Multi-core: evaluates folds concurrently using worker processes.
- Aggregation: creates final master BestConfig/Summary.csv covering all 21 strategies.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Add project root to sys.path
repo_root = Path(__file__).resolve().parents[2]
sys.path.append(str(repo_root / "training-roi" / "scripts"))

import roi_grid_search


def main():
    import multiprocessing as mp
    mp.freeze_support()

    parser = argparse.ArgumentParser(description="Batch Grid Search across all 21 strategies")
    parser.add_argument("--start_strategy", type=int, default=0, help="Starting strategy index (0..20, default: 0)")
    parser.add_argument("--end_strategy", type=int, default=20, help="Ending strategy index inclusive (0..20, default: 20)")
    parser.add_argument("--workers", type=int, default=10, help="Number of worker processes (default: 10, approx 90% CPU)")
    parser.add_argument("--force", action="store_true", help="Force recomputation of existing folds")
    args = parser.parse_args()

    new_train_root = repo_root / "training-roi"
    best_dir = new_train_root / "Data" / "NewRun2" / "CrossValidation" / "ROIBased" / "StatisticalShapeRegression" / "BestConfig"
    best_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("ROI FEATURE-TO-PELVIS: BATCH GRID SEARCH OVER ALL STRATEGIES")
    print("=" * 80)
    print(f"Strategy range : {args.start_strategy} to {args.end_strategy} (out of 0..20)")
    print(f"Workers / CPUs : {args.workers} worker processes")
    print(f"Metric mode    : Option A (Direct Vertex-to-Vertex Corresponding Euclidean Distance)")
    print(f"Cohort used    : Cohort 1 ONLY (384 subjects, 10 folds)")
    print(f"Output dir     : {best_dir}")
    print("=" * 80)

    t_batch_start = time.time()

    for s_idx in range(args.start_strategy, args.end_strategy + 1):
        summary_json = best_dir / f"BestConfig_Strategy_{s_idx}.json"
        if summary_json.exists() and not args.force:
            with open(summary_json) as f:
                data = json.load(f)
            print(f"\n[SKIP] Strategy {s_idx} (N={data.get('num_features')}) already completed! (Best Kf={data.get('best_kf')}, Kp={data.get('best_kp')}, Error={data.get('mean_validation_error_mm', 0):.4f} mm)")
            continue

        t_s0 = time.time()
        print(f"\n>>> Starting Strategy {s_idx} / {args.end_strategy} ...")
        roi_grid_search.run_strategy(
            strat_idx=s_idx,
            folds=list(range(10)),
            workers=args.workers,
            force=args.force,
        )
        print(f">>> Strategy {s_idx} completed in {(time.time() - t_s0)/60.0:.2f} minutes.")

    # Generate master Summary.csv across all 21 strategies
    print("\n" + "=" * 80)
    print("Compiling Master BestConfig/Summary.csv ...")
    master_csv = best_dir / "Summary.csv"
    rows = []
    for s in range(21):
        j_path = best_dir / f"BestConfig_Strategy_{s}.json"
        if j_path.exists():
            with open(j_path) as f:
                d = json.load(f)
            rows.append({
                "strategy_index": d.get("strategy_index", s),
                "num_features": d.get("num_features", ""),
                "best_kf": d.get("best_kf", ""),
                "best_kp": d.get("best_kp", ""),
                "mean_validation_error": f"{d.get('mean_validation_error_mm', 0):.4f}",
                "std_validation_error": f"{d.get('std_validation_error_mm', 0):.4f}",
                "num_folds": d.get("num_folds", 10),
            })

    if rows:
        with open(master_csv, "w", encoding="utf-8") as f:
            f.write("strategy_index,num_features,best_kf,best_kp,mean_validation_error,std_validation_error,num_folds\n")
            for r in rows:
                f.write(f"{r['strategy_index']},{r['num_features']},{r['best_kf']},{r['best_kp']},{r['mean_validation_error']},{r['std_validation_error']},{r['num_folds']}\n")
        print(f"Master summary saved: {master_csv} ({len(rows)}/21 strategies included)")
    print(f"All requested processing finished in {(time.time() - t_batch_start)/60.0:.2f} minutes.")
    print("=" * 80)


if __name__ == "__main__":
    main()
