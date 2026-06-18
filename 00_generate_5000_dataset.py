#!/usr/bin/env python3
"""
00_generate_5000_dataset.py

Generates the reduced dataset used for the MAJOR revision.

Target:
5000 samples total

4 scenarios

1250 samples/scenario

Output:
diverse_dataset_all_scenarios_5000.csv
"""

from pathlib import Path
import shutil

import new_project_generate_diverse_dataset as gen


##############################################################################

gen.SAMPLES_PER_SCENARIO = 1250

gen.OUTPUT_DIR = "new_project_diverse_outputs_5000"

##############################################################################


Path(gen.OUTPUT_DIR).mkdir(
        parents=True,
        exist_ok=True
)


print("Generating dataset ...")

gen.main()


src = Path(gen.OUTPUT_DIR) / "diverse_dataset_all_scenarios.csv"

dst = Path("diverse_dataset_all_scenarios_5000.csv")


if src.exists():

    shutil.copy2(src,dst)

    print()
    print("Dataset copied.")
    print(dst)

else:

    raise FileNotFoundError(src)



print()
print("DONE")

