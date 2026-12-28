"""Matplotlib styling helpers shared by the experiment scripts."""
from __future__ import annotations

import sys
from pathlib import Path

# The system pandas build tries to import optional NumPy-1.x extensions
# (bottleneck/numexpr) and prints long ABI tracebacks under NumPy 2.  The
# plotting scripts do not need those accelerators.
sys.modules["bottleneck"] = None
sys.modules["numexpr"] = None

# A NumPy-2-compatible matplotlib is installed into the project-local
# .pydeps directory on the machine used for the experiments.  Prepending it
# keeps the scripts usable even when the system interpreter has an older,
# ABI-incompatible matplotlib build.
_LOCAL_DEPS = Path(__file__).resolve().parents[1] / ".pydeps"
if _LOCAL_DEPS.exists() and str(_LOCAL_DEPS) not in sys.path:
    sys.path.insert(0, str(_LOCAL_DEPS))


def setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "font.size": 10,
        }
    )
    return plt


def save_figure(fig, base_path: str | Path) -> None:
    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), bbox_inches="tight", dpi=300)
