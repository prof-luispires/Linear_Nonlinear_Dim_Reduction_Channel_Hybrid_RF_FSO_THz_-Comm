"""
E1 - Generate the expanded 20,000-sample dataset.

This script reuses the existing physics-supported dataset generator and changes
SAMPLES_PER_SCENARIO to 5000, producing 4 × 5000 = 20,000 samples.

Expected to be placed in the same folder as:
- new_project_generate_diverse_dataset.py
- rf_channel_vectorized.py
- fso_channel_vectorized.py
- thz_channel_vectorized.py
"""
from pathlib import Path
import shutil

import new_project_generate_diverse_dataset as gen

# Override the default configuration of the original generator.
gen.SAMPLES_PER_SCENARIO = 5000
gen.OUTPUT_DIR = "new_project_diverse_outputs_20000"

if __name__ == "__main__":
    gen.main()
    out_dir = Path(gen.OUTPUT_DIR)
    src = out_dir / "diverse_dataset_all_scenarios.csv"
    dst = Path("diverse_dataset_all_scenarios_20000.csv")
    if src.exists():
        shutil.copy2(src, dst)
        print(f"[OK] Copied final dataset to: {dst.resolve()}")
    else:
        raise FileNotFoundError(f"Expected dataset was not generated: {src}")
