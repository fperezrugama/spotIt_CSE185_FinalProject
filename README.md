# Spot It! Card Matching

CSE 185 Computer Vision final project at UC Merced. The goal is to identify the single symbol shared by two eight-symbol Spot It! cards in one photograph. Phase 1 establishes the project layout and development environment.

## Setup on Apple Silicon

Use a native arm64 installation of Python 3.12. From the repository root, use the standalone interpreter to create a local virtual environment. The path below is for the Python.org macOS installer.

```sh
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -m pip check
```

`requirements.in` lists direct dependencies. `requirements.txt` pins the versions resolved for Python 3.12 on Apple Silicon.

## Run the notebook in VS Code

1. Open the repository folder and install the recommended Microsoft Python and Jupyter extensions.
2. Run **Python: Select Interpreter** from the Command Palette and choose `.venv/bin/python`.
3. Open [Environment check](notebooks/00_environment_check.ipynb). In **Select Kernel**, choose **Python Environments** and pick the project's `.venv`.
4. Run all cells. The notebook checks that the kernel uses the project environment and imports the baseline libraries.

See [Jupyter Notebooks in VS Code](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) for kernel selection details.

## Repository layout

| Path | Purpose |
| --- | --- |
| `data/raw/` | Original card photographs |
| `data/processed/` | Derived images and intermediate data |
| `notebooks/` | Environment checks and future experiments |
| `src/spotit/` | Reusable Python code for later phases |
| `results/` | Generated figures, metrics, and other evaluation outputs |

Git tracks the directory placeholders. Photos, derived data, generated results, and the local environment are ignored.
