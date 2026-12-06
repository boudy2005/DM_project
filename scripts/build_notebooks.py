"""Generate and execute the project notebooks.

    python scripts/build_notebooks.py            # build + execute all
    python scripts/build_notebooks.py 01 03      # only some
"""
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from nb_helpers import notebook  # noqa: E402

import nb01_eda, nb02_prep, nb03_models, nb04_clusters, nb05_bonus  # noqa: E402,E401

NOTEBOOKS = {
    "01": ("01_data_understanding_eda.ipynb", nb01_eda.CELLS),
    "02": ("02_preprocessing_feature_engineering.ipynb", nb02_prep.CELLS),
    "03": ("03_modeling_evaluation.ipynb", nb03_models.CELLS),
    "04": ("04_clustering_insights_future_work.ipynb", nb04_clusters.CELLS),
    "05": ("05_bonus_assistant_whatif.ipynb", nb05_bonus.CELLS),
}
OUT = HERE.parent / "notebooks"


def main(which):
    OUT.mkdir(exist_ok=True)
    for key in which:
        fname, cells = NOTEBOOKS[key]
        nb = notebook(cells)
        print(f"executing {fname} ...", flush=True)
        ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(OUT)}})
        nbformat.write(nb, OUT / fname)
        print(f"  wrote {OUT / fname}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(NOTEBOOKS))
