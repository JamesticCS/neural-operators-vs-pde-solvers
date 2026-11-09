"""Make every figure from experiments/results/*.json (no training or solving here).

    python scripts/make_figures.py        # or: make figures

Writes figures/<name>.pdf and .png, plus markdown tables for results that read
better as numbers. Figures whose results file is missing are skipped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

RESULTS = Path("experiments/results")
OUT = Path("figures")

# Reference categorical palette, slots 1-3 in fixed order (identity follows the model).
COLORS = {"fno": "#257de0", "deeponet": "#f47230", "unet": "#00b894"}
LABELS = {"fno": "FNO", "deeponet": "DeepONet", "unet": "U-Net"}
MARKERS = {"fno": "o", "deeponet": "s", "unet": "^"}  # secondary encoding, not colour alone
MODELS = ("fno", "deeponet", "unet")
PDE_LABELS = {"advection": "Advection", "heat": "Heat", "wave": "Wave", "burgers_viscous": "Burgers (viscous)",
              "burgers_inviscid": "Burgers (inviscid)", "kdv": "KdV", "allen_cahn": "Allen-Cahn",
              "nls": "NLS", "darcy": "Darcy 2D", "ks": "Kuramoto-Sivashinsky", "gray_scott": "Gray-Scott 2D"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "lines.markersize": 4.5,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(name: str):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"figures/{name}.pdf")


def legend_row(fig, models=MODELS):
    handles = [plt.Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=LABELS[m]) for m in models]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0))


def e1_heatmap():
    r = load("e1_accuracy")
    if not r:
        return
    pdes = list(r["pdes"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 0.45 * len(pdes) + 1.6), sharey=True)
    vals = [r["pdes"][p]["models"][m]["by_group"][g]["mean"] for p in pdes for m in MODELS
            for g in r["pdes"][p]["groups"] if m in r["pdes"][p]["models"]]
    norm = LogNorm(vmin=min(vals), vmax=max(vals))
    for ax, m in zip(axes, MODELS):
        ncol = max(len(r["pdes"][p]["groups"]) for p in pdes)
        grid = np.full((len(pdes), ncol), np.nan)
        for i, p in enumerate(pdes):
            for k, g in enumerate(r["pdes"][p]["groups"]):
                grid[i, k] = r["pdes"][p]["models"][m]["by_group"][g]["mean"]
        im = ax.imshow(grid, norm=norm, cmap="Blues", aspect="auto")
        for i in range(grid.shape[0]):
            for k in range(grid.shape[1]):
                if np.isfinite(grid[i, k]):
                    dark = norm(grid[i, k]) > 0.6
                    ax.text(k, i, f"{grid[i, k]:.0e}".replace("e-0", "e-"), ha="center", va="center", fontsize=6.5,
                            color="#ffffff" if dark else INK)
        ax.set_title(LABELS[m], color=INK)
        ax.set_xticks(range(ncol), ["rough", "", "", "", "smooth", "steps"][:ncol], fontsize=7, rotation=45, ha="right")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(range(len(pdes)), [PDE_LABELS.get(p, p) for p in pdes])
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("median relative $L^2$ error (mean over seeds)")
    cb.outline.set_visible(False)
    fig.suptitle("E1  Test error by initial-condition smoothness (GRF exponent $\\alpha$ bins; KdV: soliton speed)",
                 y=1.02, color=INK)
    save(fig, "e1_accuracy_heatmap")


def small_multiples(pdes, ncols=3, w=3.1, h=2.3):
    nrows = int(np.ceil(len(pdes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    for ax in axes.flat[len(pdes):]:
        ax.set_visible(False)
    return fig, list(axes.flat)


def e3_resolution():
    r = load("e3_resolution")
    if not r:
        return
    ns = r["resolutions"]
    pdes = list(r["pdes"])
    fig, axes = small_multiples(pdes)
    for ax, p in zip(axes, pdes):
        for m in MODELS:
            if m not in r["pdes"][p]:
                continue
            y = [r["pdes"][p][m][str(n)]["mean"]["mean"] for n in ns]
            lo = [r["pdes"][p][m][str(n)]["mean"]["min"] for n in ns]
            hi = [r["pdes"][p][m][str(n)]["mean"]["max"] for n in ns]
            ax.fill_between(ns, lo, hi, color=COLORS[m], alpha=0.15, linewidth=0)
            ax.plot(ns, y, color=COLORS[m], marker=MARKERS[m])
        ax.axvline(128, color=AXIS, linewidth=0.8, linestyle=":")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.set_title(PDE_LABELS.get(p, p), color=INK)
    for ax in axes[::3]:
        ax.set_ylabel("mean relative $L^2$ error")
    for ax in axes[-3:]:
        ax.set_xlabel("test grid $n$ (trained at 128)")
    legend_row(fig)
    fig.text(0.5, -0.02, "DeepONet and U-Net resample input to 128 and output back to n; band = min-max over seeds.",
             ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "e3_resolution")


def e7_spectral():
    r = load("e7_spectral")
    if not r:
        return
    pdes = list(r)
    fig, axes = small_multiples(pdes)
    for ax, p in zip(axes, pdes):
        true = np.array(r[p]["true"])
        k = np.arange(len(true))
        ax.plot(k[1:], true[1:], color=INK2, linestyle="--", linewidth=1.0, label="solution")
        for m in MODELS:
            if m in r[p]["models"]:
                ax.plot(k[1:], r[p]["models"][m]["error"]["mean"][1:], color=COLORS[m])
        ax.axvline(16, color=AXIS, linewidth=0.8, linestyle=":")
        ax.set_yscale("log")
        ax.set_ylim(bottom=max(1e-8, ax.get_ylim()[0]))
        ax.set_title(PDE_LABELS.get(p, p), color=INK)
    for ax in axes[::3]:
        ax.set_ylabel("amplitude / total norm")
    for ax in axes[-3:]:
        ax.set_xlabel("wavenumber $k$ (dotted: FNO's 16 modes)")
    handles = [plt.Line2D([], [], color=INK2, linestyle="--", label="true solution")] + \
              [plt.Line2D([], [], color=COLORS[m], label=f"{LABELS[m]} error") for m in MODELS]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "e7_spectral")


def e4_table():
    r = load("e4_physics")
    if not r:
        return
    names = {"mean_drift": "mean drift", "norm_drift": "$L^2$-norm drift", "overshoot": "overshoot",
             "overshoot_share_1pct": "share overshooting >1%", "tv_excess": "TV excess",
             "tv_increase_share": "share with TV increase"}
    lines = ["# E4 physical consistency (test set, n = 128, mean over samples, mean over seeds)", "",
             "| PDE | metric | exact | " + " | ".join(LABELS[m] for m in MODELS) + " |",
             "|---|---|---|" + "---|" * len(MODELS)]
    for p, e in r.items():
        for key, label in names.items():
            if key not in e["reference"]:
                continue
            cells = [f"{e['models'][m][key]['mean']['mean']:.2e}" if key in e["models"].get(m, {}) else "-" for m in MODELS]
            lines.append(f"| {PDE_LABELS.get(p, p)} | {label} | {e['reference'][key]:.1e} | " + " | ".join(cells) + " |")
    OUT.mkdir(exist_ok=True)
    (OUT / "e4_physics.md").write_text("\n".join(lines) + "\n")
    print("figures/e4_physics.md")


def core_table():
    r = load("core")
    if not r:
        return
    s = r["summary"]
    modes = (load("ablations") or {}).get("modes", {})
    pdes = list(dict.fromkeys(k.split("/")[0] for k in s))
    lines = ["# Core test error (relative L2, n = 128): mean over seeds of the per-run mean ± seed std", "",
             "| PDE | " + " | ".join(LABELS[m] for m in MODELS) + " | FNO, 64 modes (post hoc) |",
             "|---|" + "---|" * (len(MODELS) + 1)]
    for p in pdes:
        cells = []
        for m in MODELS:
            c = s.get(f"{p}/{m}")
            cells.append(f"{c['mean']:.2e} ({c['seeds']} seeds, ±{c['seed_std']:.0e})" if c else "-")
        f64 = modes.get(p, {}).get("64")
        cells.append(f"{f64['flat']['mean']:.2e} ({f64['flat']['seeds']} seeds, ±{f64['flat']['std']:.0e})" if f64 else "-")
        lines.append(f"| {PDE_LABELS.get(p, p)} | " + " | ".join(cells) + " |")
    lines += ["", "FNO uses the pre-declared 16 Fourier modes. The last column is a post hoc ablation "
              "(experiments/GATES.md): on advection and wave the ranking is decided by the mode cutoff. "
              "The data are band-limited to k <= 63, so 64 modes contain these linear solution operators exactly, "
              "and only FNO was given a capacity sweep."]
    OUT.mkdir(exist_ok=True)
    (OUT / "core_table.md").write_text("\n".join(lines) + "\n")
    print("figures/core_table.md")


def fno_modes():
    """FNO error against retained Fourier modes, with the other models' core errors for reference."""
    r, core = load("ablations"), load("core")
    if not r or not core:
        return
    pdes = [p for p in r["modes"] if r["modes"][p]]
    fig, axes = small_multiples(pdes)
    for ax, p in zip(axes, pdes):
        cell = r["modes"][p]
        ms = sorted(int(m) for m in cell)
        y = [cell[str(m)]["flat"]["mean"] for m in ms]
        lo = [cell[str(m)]["flat"]["min"] for m in ms]
        hi = [cell[str(m)]["flat"]["max"] for m in ms]
        ax.fill_between(ms, lo, hi, color=COLORS["fno"], alpha=0.15, linewidth=0)
        ax.plot(ms, y, color=COLORS["fno"], marker=MARKERS["fno"])
        for m in ("deeponet", "unet"):
            c = core["summary"].get(f"{p}/{m}")
            if c:
                ax.axhline(c["mean"], color=COLORS[m], linestyle="--", linewidth=1.0)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ms, [str(m) for m in ms])
        ax.set_title(PDE_LABELS.get(p, p), color=INK)
    for ax in axes[::3]:
        ax.set_ylabel("mean relative $L^2$ error")
    for ax in axes[-3:]:
        ax.set_xlabel("FNO Fourier modes (core: 16; n = 128)")
    handles = [plt.Line2D([], [], color=COLORS["fno"], marker=MARKERS["fno"], label="FNO (seeds 0-2, band min-max)")] + \
              [plt.Line2D([], [], color=COLORS[m], linestyle="--", label=f"{LABELS[m]} (core)") for m in ("deeponet", "unet")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.02, "Post hoc ablation; the main table keeps the pre-declared 16 modes.",
             ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fno_modes")


def wave_loss_table():
    r = load("ablations")
    if not r or not r.get("wave_loss"):
        return
    lines = ["# Wave: training loss over [u, u_t] flattened (core) vs each channel weighted equally (post hoc)", "",
             "Test relative L2 (n = 128), mean over seeds 0-2 ± seed std. The flat metric is dominated by u_t.", "",
             "| model | loss | flat | u | u_t |", "|---|---|---|---|---|"]
    for m in MODELS:
        for loss, s in r["wave_loss"].get(m, {}).items():
            cells = [f"{s[k]['mean']:.2e} ± {s[k]['std']:.0e}" for k in ("flat", "ch0", "ch1")]
            lines.append(f"| {LABELS[m]} | {loss} | " + " | ".join(cells) + " |")
    OUT.mkdir(exist_ok=True)
    (OUT / "wave_loss.md").write_text("\n".join(lines) + "\n")
    print("figures/wave_loss.md")


FIGURES = [core_table, e1_heatmap, e3_resolution, e4_table, e7_spectral, fno_modes, wave_loss_table]

if __name__ == "__main__":
    only = set(sys.argv[1:])
    for f in FIGURES:
        if not only or f.__name__ in only:
            f()
