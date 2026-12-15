"""Reproduce Section 3.4 from the four archived development histories.

Run with PYTHONPATH=src .venv/bin/python -m spotit.models.plot_report_comparison
--output-dir <new-directory>. Existing exports are never overwritten.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from .plot_history import comparison_fields

ROOT = Path(__file__).resolve().parents[3]
SOURCES = {
    "E1": "results/cnn-2l7kvzpu/cnn.history.json",
    "E5": "results/cnn_v2-ue9vr44j/cnn_v2.history.json",
    "E3a": "results/resnet18-se4c6ex3/resnet18-frozen.history.json",
    "E3b": "results/resnet18-se4c6ex3/resnet18-layer4.history.json",
}
STYLE = {
    "font.size": 7, "axes.labelsize": 8, "pdf.fonttype": 42, "path.simplify": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
    "axes.edgecolor": "#465260", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "lines.dash_capstyle": "round",
}


def load_histories():
    manifest = json.loads((ROOT / "docs/model_deliverables.json").read_text())
    histories = {}
    for name, path in SOURCES.items():
        data = (ROOT / path).read_bytes()
        expected = manifest["files"][path]
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected["sha256"] or len(data) != expected["bytes"]:
            raise ValueError(f"History differs from the deliverable manifest: {path}")
        history = json.loads(data)
        if history["dataset"]["manifest_sha256"] != manifest["metadata_sha256"]:
            raise ValueError(f"Unexpected dataset for {name}")
        fields = comparison_fields(history)
        if histories and fields != comparison_fields(histories["E1"]):
            raise ValueError(f"Incompatible comparison for {name}")
        best = min(history["epochs"], key=lambda row: row["validation"]["loss"])
        if best["epoch"] != history["best_epoch"] or best["validation"] != history["best_validation"]:
            raise ValueError(f"Inconsistent checkpoint metadata for {name}")
        histories[name] = history
        print(name, digest)
    return histories


@plt.rc_context(STYLE)
def build_figure(histories):
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.85), sharex=True)
    fig.subplots_adjust(left=.153, right=.969, bottom=.10, top=.804, hspace=.30)
    colors = ["#1261a0", "#bc5006", "#00775e", "#00775e"]
    styles = [(0, (4, 2)), (0, (1, 1.75)), "-", "-"]
    boundary = len(histories["E3a"]["epochs"])
    lines = []
    for j, ax in enumerate(axes):
        ax.set_xlim(.5, 40.6)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
        ax.set_ylim(*[(-2, 104), (-.17, 4.23)][j])
        ax.set_yticks([0, 25, 50, 75, 100] if j == 0 else range(5))
        ax.grid(axis="y", linewidth=.4, color="#d4dae0")
        ax.set_axisbelow(True)
        ax.axvline(boundary + .5, ls=(0, (3, 2)), color="#555c67", lw=.75)
        ax.set_ylabel(["Validation accuracy (%)", "Cross-entropy (nats)"][j])
        ax.text(-.145, 1.108, ["(a)", "(b)"][j], transform=ax.transAxes, weight="bold", fontsize=8)
        # Keep separate line segments because layer4 resumes from the best frozen weights.
        for i, name in enumerate(SOURCES):
            history = histories[name]
            rows = history["epochs"]
            offset = boundary if name == "E3b" else 0
            x = [r["epoch"] + offset for r in rows]
            y = [r["validation"]["loss"] if j else r["validation"]["accuracy"] * 100 for r in rows]
            line, = ax.plot(x, y, ls=styles[i], lw=1.08, color=colors[i], solid_capstyle="round")
            if not j and i < 3:
                lines.append(line)
            b = x.index(history["best_epoch"] + offset)
            ax.plot(x[b], y[b], marker="D", ms=4.1, mec=colors[i], mfc="white", mew=1.05, zorder=5)
    axes[1].set_xlabel("Epoch", labelpad=2)
    for x, label in [(.25, "E3a   Frozen backbone"), (.75, "E3b   Layer4 fine-tuning")]:
        axes[0].text(x, 1.052, label, transform=axes[0].transAxes, ha="center", size=6.9, color=colors[2])
    lines.append(Line2D([], [], marker="D", ms=4, mec="black", mfc="white", ls="none"))
    fig.legend(lines, ["E1  Original CNN", "E5  Regularized CNN V2", "E3  ResNet18",
                       "Minimum validation loss"], loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(.512, 1.003), columnspacing=1.25, handlelength=2,
               handletextpad=.6, labelspacing=.52, fontsize=7.15)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    directory = parser.parse_args().output_dir
    targets = [directory / f"report-model-comparison.{ext}" for ext in ("pdf", "png")]
    for path in targets:
        if path.exists() or path.is_symlink():
            parser.error(f"Refusing to overwrite {path}")
    histories = load_histories()
    directory.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = build_figure(histories)
        try:
            for path in targets:
                with path.open("xb") as stream:
                    fig.savefig(stream, format=path.suffix[1:], dpi=600, metadata={"CreationDate": None}
                                if path.suffix == ".pdf" else None)
                print(path)
        finally:
            plt.close(fig)


if __name__ == "__main__":
    main()
