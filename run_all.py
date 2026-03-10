"""
One-Click Runner: Execute all experiments in order
Usage: python run_all.py
"""
import subprocess
import sys
import os
import time

BASE_DIR = r"c:\Users\21764\CodeBuddy\20260309033711"

steps = [
    ("Step 1: EDA",              "01_eda.py"),
    ("Step 2: Text Embedding",   "02_text_embedding.py"),
    ("Step 3: Prepare Dataset",  "03_prepare_dataset.py"),
    ("Exp 1: SOTA Baselines",    "06_exp1_baselines.py"),
    ("Exp 2: Ablation Study",    "07_exp2_ablation.py"),
    ("Exp 3: Cross-Category",    "08_exp3_category.py"),
    ("Exp 4: Temporal Split",    "09_exp4_temporal_split.py"),
]

log_path = os.path.join(BASE_DIR, "outputs", "run_log.txt")
os.makedirs(os.path.join(BASE_DIR, "outputs"), exist_ok=True)

total_start = time.time()

with open(log_path, "w", encoding="utf-8") as log:
    for step_name, script in steps:
        print(f"\n{'='*60}")
        print(f"  {step_name}")
        print(f"{'='*60}")
        log.write(f"\n{'='*60}\n{step_name}\n{'='*60}\n")

        script_path = os.path.join(BASE_DIR, script)
        t0 = time.time()

        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=False,
            cwd=BASE_DIR,
        )

        elapsed = time.time() - t0
        status  = "OK" if result.returncode == 0 else f"FAILED (code {result.returncode})"
        msg = f"  [{status}] {step_name} — {elapsed/60:.1f} min"
        print(msg)
        log.write(msg + "\n")

        if result.returncode != 0:
            print(f"  ERROR in {script}, stopping pipeline.")
            log.write("  Pipeline stopped due to error.\n")
            break

total_elapsed = time.time() - total_start
print(f"\nTotal time: {total_elapsed/60:.1f} min")
print(f"Log saved to: {log_path}")
print("\nAll outputs saved under:", os.path.join(BASE_DIR, "outputs"))
