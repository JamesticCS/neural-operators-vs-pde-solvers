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


def load_tiers(name: str, key: str | None = None):
    """Core result merged with its next-tier counterpart (<name>_next), PDE by PDE."""
    core, nxt = load(name), load(f"{name}_next")
    if not core:
        return None
    if nxt:
        if key:
            core[key] = {**core[key], **nxt[key]}
        else:
            core = {**core, **nxt}
    return core


def label_edges(axes, ncols, ylabel, xlabel):
    for ax in axes[::ncols]:
        ax.set_ylabel(ylabel)
    visible = [ax for ax in axes if ax.get_visible()]
    for ax in visible[-ncols:]:
        ax.set_xlabel(xlabel)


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
    r = load_tiers("e1_accuracy", "pdes")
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
    nxt = [i for i, p in enumerate(pdes) if p in ("allen_cahn", "nls")]
    if nxt:  # next tier below a rule
        for ax in axes:
            ax.axhline(nxt[0] - 0.5, color=INK, linewidth=1.0)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("median relative $L^2$ error (mean over seeds)")
    cb.outline.set_visible(False)
    fig.suptitle("E1  Test error by initial-condition smoothness (GRF exponent $\\alpha$ bins; KdV: soliton speed)",
                 y=1.02, color=INK)
    fig.text(0.5, -0.04, "Rows below the rule: next tier (Allen-Cahn, focusing NLS).", ha="center", color=INK2, fontsize=7.5)
    save(fig, "e1_accuracy_heatmap")


def small_multiples(pdes, ncols=3, w=3.1, h=2.3):
    nrows = int(np.ceil(len(pdes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    for ax in axes.flat[len(pdes):]:
        ax.set_visible(False)
    return fig, list(axes.flat)


def e3_resolution():
    r = load_tiers("e3_resolution", "pdes")
    if not r:
        return
    ns = r["resolutions"]
    pdes = list(r["pdes"])
    fig, axes = small_multiples(pdes, ncols=4, w=2.6)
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
    label_edges(axes, 4, "mean relative $L^2$ error", "test grid $n$ (trained at 128)")
    legend_row(fig)
    fig.text(0.5, -0.02, "DeepONet and U-Net resample input to 128 and output back to n; band = min-max over seeds.",
             ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "e3_resolution")


def e7_spectral():
    r = load_tiers("e7_spectral")
    if not r:
        return
    pdes = list(r)
    fig, axes = small_multiples(pdes, ncols=4, w=2.6)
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
    label_edges(axes, 4, "amplitude / total norm", "wavenumber $k$ (dotted: FNO's 16 modes)")
    handles = [plt.Line2D([], [], color=INK2, linestyle="--", label="true solution")] + \
              [plt.Line2D([], [], color=COLORS[m], label=f"{LABELS[m]} error") for m in MODELS]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "e7_spectral")


def e4_table():
    r = load_tiers("e4_physics")
    if not r:
        return
    names = {"mean_drift": "mean drift", "norm_drift": "$L^2$-norm drift", "overshoot": "overshoot",
             "overshoot_share_1pct": "share overshooting >1%", "tv_excess": "TV excess",
             "tv_increase_share": "share with TV increase", "energy_error": "energy error",
             "energy_increase_share": "share with energy increase", "mass_drift": "mass drift",
             "hamiltonian_drift": "Hamiltonian drift"}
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
    (OUT / "e4_physics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    (OUT / "core_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    (OUT / "wave_loss.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("figures/wave_loss.md")


def summary_table(name: str, title: str):
    r = load(name)
    if not r:
        return
    s = r["summary"]
    pdes = list(dict.fromkeys(k.split("/")[0] for k in s))
    lines = [f"# {title}: mean over seeds of the per-run mean ± seed std", "",
             "| PDE | " + " | ".join(LABELS[m] for m in MODELS) + " |", "|---|" + "---|" * len(MODELS)]
    for p in pdes:
        cells = []
        for m in MODELS:
            c = s.get(f"{p}/{m}")
            cells.append(f"{c['mean']:.2e} ({c['seeds']} seeds, ±{c['seed_std']:.0e})" if c else "-")
        lines.append(f"| {PDE_LABELS.get(p, p)} | " + " | ".join(cells) + " |")
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"figures/{name}_table.md")


def next_table():
    summary_table("next", "Next tier test error (relative L2, n = 128)")


def hard_table():
    summary_table("hard", "Hard tier test error (relative L2 at 64; KS and Gray-Scott: one step)")


def _curve(entries):
    """Mean over seeds of per-seed median error curves (non-finite values kept as NaN)."""
    c = np.array([np.asarray(e["error_curve_median"], float) for e in entries])
    c[~np.isfinite(c)] = np.nan
    return np.nanmean(c, axis=0) if len(c) > 1 else c[0]


def _vpt(v):
    return v["mean"] if isinstance(v, dict) else float(v)


SOLVER_STYLES = ("-", "--", ":")
BASELINE_STYLE = {"solver_n32": "-", "solver_n64": "-", "solver_n64_dt0.25": "--", "solver_n128": "--",
                  "persistence": ":"}


def e5_rollouts():
    r = load("e5_rollout")
    if not r:
        return
    ks, gs = r["ks"], r["gray_scott"]
    lam = r.get("ks_lyapunov_exponent", 0.048)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), gridspec_kw={"width_ratios": [1.0, 1.15, 1.15]})

    ax = axes[0]
    rows = []
    for m in sorted(MODELS, key=lambda m: -ks[m]["vpt_median"]["mean"]):
        rows.append((LABELS[m], ks[m]["vpt_median"], ks[m]["chaos_floor_vpt_median"], COLORS[m], MARKERS[m]))
    names = {"solver_n32": "solver, 32 points", "solver_n64_dt0.25": "solver, 64 pts, dt 0.25", "persistence": "persistence"}
    base = [(names.get(k, k), _vpt(v["vpt_median"])) for k, v in ks["baselines"].items()]
    y = 0
    for label, v, floor, c, mk in rows:
        ax.plot([v["min"], v["max"]], [y, y], color=c, linewidth=1.2)
        ax.plot(v["mean"], y, marker=mk, color=c, markersize=6, linestyle="none")
        ax.plot(floor["mean"], y, marker=mk, markerfacecolor="white", markeredgecolor=c, markersize=6, linestyle="none")
        ax.text(-3, y, label, ha="right", va="center", fontsize=8)
        y += 1
    for label, v in sorted(base, key=lambda b: -b[1]):
        ax.plot(v, y, marker="D", color=INK, markersize=5, linestyle="none")
        ax.text(-3, y, label, ha="right", va="center", fontsize=8)
        y += 1
    ax.set_yticks([])
    ax.set_ylim(y - 0.5, -0.5)
    ax.set_xlim(0, max([b[1] for b in base] + [rw[2]["max"] for rw in rows]) * 1.08)
    ax.set_xlabel(f"valid prediction time (1 Lyapunov time = {1 / lam:.0f})")
    ax.set_title("KS: time until error > 0.4", color=INK)
    ax.grid(axis="y", visible=False)

    def curves(ax, d, baselines, title, ylab):
        t = np.arange(len(d["fno"]["per_seed"][0]["error_curve_median"])) * d["dt_save"]
        for m in MODELS:
            ax.plot(t[1:], _curve(d[m]["per_seed"])[1:], color=COLORS[m])  # t = 0 has zero error
        for k, v in baselines.items():
            ls = BASELINE_STYLE[k]
            ax.plot(t[1 : len(v["error_curve_median"])], np.asarray(v["error_curve_median"], float)[1:], color=INK,
                    linestyle=ls, linewidth=1.1)
        ax.set_yscale("log")
        ax.set_title(title, color=INK)
        ax.set_xlabel("time")
        if ylab:
            ax.set_ylabel(ylab)

    curves(axes[1], ks, ks["baselines"], "KS: rollout error", "median relative $L^2$ error")
    axes[1].axhline(r.get("vpt_threshold", 0.4), color=AXIS, linestyle=":", linewidth=0.8)
    curves(axes[2], gs, gs["baselines"], "Gray-Scott: rollout error (DeepONet blows up)", None)
    axes[2].set_ylim(top=10)
    handles = [plt.Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=LABELS[m]) for m in MODELS] + \
              [plt.Line2D([], [], color="#999999", marker="o", markerfacecolor="white", linestyle="none",
                          label="chaos floor (hollow)")] + \
              [plt.Line2D([], [], color=INK, linestyle=ls, label=lab) for ls, lab in
               zip(SOLVER_STYLES, ("coarse solver (KS 32 pts / GS 64$^2$)", "solver (KS 64 pts dt 0.25 / GS 128$^2$)",
                                   "persistence"))]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.tight_layout()
    save(fig, "e5_rollouts")


def e6_data_efficiency():
    r = load("e6_data_efficiency")
    if not r:
        return
    ns = r["sizes"]
    pdes = list(r["pdes"])
    fig, axes = small_multiples(pdes, ncols=4, w=2.6, h=2.4)
    for ax, p in zip(axes, pdes):
        for m in MODELS:
            e = r["pdes"][p][m]["error"]
            y = [e[str(n)]["mean"] for n in ns]
            ax.fill_between(ns, [e[str(n)]["min"] for n in ns], [e[str(n)]["max"] for n in ns],
                            color=COLORS[m], alpha=0.15, linewidth=0)
            ax.plot(ns, y, color=COLORS[m], marker=MARKERS[m])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ns, ["300", "1k", "3k", "10k"])
        ax.minorticks_off()
        ax.set_title(PDE_LABELS.get(p, p), color=INK)
    label_edges(axes, 4, "mean relative $L^2$ error", "training samples")
    legend_row(fig)
    fig.text(0.5, -0.04, "Same number of optimizer steps at every size; band = min-max over 3 seeds; "
             "10k = core runs (seeds 0-2).", ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "e6_data_efficiency")


def darcy_resolution():
    r = load("darcy_resolution")
    if not r:
        return
    ns = r["resolutions"]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for m in MODELS:
        c = r["models"][m]
        ax.fill_between(ns, [c[str(n)]["min"] for n in ns], [c[str(n)]["max"] for n in ns], color=COLORS[m],
                        alpha=0.15, linewidth=0)
        ax.plot(ns, [c[str(n)]["mean"] for n in ns], color=COLORS[m], marker=MARKERS[m], label=LABELS[m])
    ax.axvline(64, color=AXIS, linewidth=0.8, linestyle=":")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ns, [f"{n}$^2$" for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("test grid (trained at 64$^2$)")
    ax.set_ylabel("mean relative $L^2$ error")
    ax.set_title("Darcy 2D across test grids", color=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "darcy_resolution")


E2_REGIMES = {"throughput": ("200 queries at once", "solver on all cores; surrogate batch 200"),
              "latency": ("one query at a time", "solver on 1 thread; surrogate batch 1")}


def e2_pareto():
    r = load("e2_timing")
    if not r:
        return
    pdes = list(r["pdes"])
    for regime, (what, how) in E2_REGIMES.items():
        fig, axes = small_multiples(pdes, ncols=3, w=3.0, h=2.4)
        for ax, p in zip(axes, pdes):
            d = r["pdes"][p]
            sol = d["solver"]
            ax.plot([s[regime] for s in sol], [max(s["error"], 1e-8) for s in sol], color=INK, marker="D",
                    markersize=4, linewidth=1.0)
            for s in (sol[0], sol[-1]):
                ax.annotate(str(s["n"]), (s[regime], max(s["error"], 1e-8)), textcoords="offset points",
                            xytext=(4, 3), fontsize=6.5, color=INK2)
            for m in MODELS:
                if m not in d["surrogates"]:
                    continue
                sm = d["surrogates"][m]
                t = sm["times"]
                if "cuda" in t:
                    ax.plot(t["cuda"][regime], sm["error_mean"], marker=MARKERS[m], color=COLORS[m], markersize=6,
                            linestyle="none")
                ax.plot(t["cpu"][regime], sm["error_mean"], marker=MARKERS[m], markerfacecolor="white",
                        markeredgecolor=COLORS[m], markersize=6, linestyle="none")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(PDE_LABELS.get(p, p), color=INK)
        label_edges(axes, 3, "mean relative $L^2$ error", "seconds per query")
        handles = [plt.Line2D([], [], color=INK, marker="D", markersize=4, label="classical solver (grid n labelled)")] + \
                  [plt.Line2D([], [], color=COLORS[m], marker=MARKERS[m], linestyle="none", label=f"{LABELS[m]} GPU")
                   for m in MODELS] + \
                  [plt.Line2D([], [], color="#999999", marker="o", markerfacecolor="white", linestyle="none",
                              label="hollow: same model on CPU")]
        fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
        fig.text(0.5, -0.03, f"E2 speed vs accuracy, {what} ({how}). Lower left is better; errors below 1e-8 drawn at 1e-8.", ha="center",
                 color=INK2, fontsize=7.5)
        fig.tight_layout()
        save(fig, f"e2_pareto_{regime}")
    lines = ["# E2 break-even: queries needed before data generation + training pay off", "",
             "GPU surrogate against the cheapest solver grid that is at least as accurate. "
             "Offline cost = train + val data generation + training (seed 0). '-' = surrogate not faster.", "",
             "| PDE | model | error | offline (s) | matched solver n | queries, one at a time | queries, batched |",
             "|---|---|---|---|---|---|---|"]
    for p in pdes:
        for m in MODELS:
            sm = r["pdes"][p]["surrogates"].get(m)
            if not sm or not sm.get("break_even"):
                continue
            be = sm["break_even"]
            q = {k: (f"{v['queries']:.3g}" if v.get("queries") else "-") for k, v in be.items()}
            n = be["throughput"].get("matched_solver_n") or "-"
            lines.append(f"| {PDE_LABELS.get(p, p)} | {LABELS[m]} | {sm['error_mean']:.2e} | "
                         f"{sm['offline']['total']:.0f} | {n} | {q['latency']} | {q['throughput']} |")
    (OUT / "e2_break_even.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("figures/e2_break_even.md")


def c1_conservative():
    r = load("c1_conservative")
    if not r:
        return
    maps = r["map_rollouts"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, p in zip(axes, ("kdv", "nls")):
        d = maps[p]
        k = np.arange(1, len(d["times"]) + 1)
        for m in MODELS:
            ax.plot(k, d["models"][m]["plain"]["mean"][1:], color=COLORS[m], marker=MARKERS[m], markersize=3.5)
            ax.plot(k, d["models"][m]["projected"]["mean"][1:], color=COLORS[m], linestyle="--", linewidth=1.2)
        ax.set_yscale("log")
        ax.set_xticks(k)
        ax.set_xlabel(f"maps applied (each T = {d['times'][0]:g})")
        ax.set_title(f"{PDE_LABELS[p]}: T-map applied repeatedly", color=INK)
    axes[0].set_ylabel("mean relative $L^2$ error")
    handles = [plt.Line2D([], [], color=COLORS[m], marker=MARKERS[m], label=LABELS[m]) for m in MODELS] + \
              [plt.Line2D([], [], color=INK2, linestyle="--", label="projected onto invariants every map")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.tight_layout()
    save(fig, "c1_conservative")
    a = r["single_step"]
    lines = ["# Contribution 1: test error before and after projecting onto conserved quantities (one step)", "",
             "Mean over seeds; change in percent. Drift: model's invariant error (means: fraction of RMS; "
             "norms and mass: fraction of the initial value).", "",
             "| PDE | invariants | model | error | projected | change | drift |", "|---|---|---|---|---|---|---|"]
    for p, e in a.items():
        for m in MODELS:
            if m in e["models"]:
                c = e["models"][m]
                drift = ", ".join(f"{x:.1e}" for x in c["invariant_drift"])
                lines.append(f"| {PDE_LABELS.get(p, p)} | {e['kind']} | {LABELS[m]} | {c['error']['mean']:.3e} | "
                             f"{c['error_projected']['mean']:.3e} | {100 * c['change']['mean']:+.1f}% | {drift} |")
    (OUT / "c1_conservative.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("figures/c1_conservative.md")


C2_PANELS = ("heat", "burgers_inviscid", "nls", "darcy")


def c2_indicator():
    r = load("c2_indicator")
    path = RESULTS / "c2_indicator_samples.npz"
    if not r or not path.exists():
        return
    smp = np.load(path)
    fig, axes = plt.subplots(1, len(C2_PANELS), figsize=(10.4, 2.6))
    for ax, p in zip(axes, C2_PANELS):
        for m in MODELS:
            s, e = smp[f"{p}/{m}/spread"], smp[f"{p}/{m}/error_ensemble"]
            ax.scatter(s, e, s=3, color=COLORS[m], marker=MARKERS[m], alpha=0.35, linewidths=0, rasterized=True)
        ax.set_xscale("log")
        ax.set_yscale("log")
        rho = ", ".join(f"{r[p][m]['ensemble']['spearman']:.2f}" for m in MODELS)
        ax.set_title(f"{PDE_LABELS[p]}  (Spearman {rho})", color=INK, fontsize=8)
        ax.set_xlabel("seed spread (no truth needed)")
    axes[0].set_ylabel("actual error of ensemble mean")
    legend_row(fig)
    fig.text(0.5, -0.04, "One dot per test sample; Spearman in FNO, DeepONet, U-Net order. All PDEs: "
             "figures/c2_indicator.md.", ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "c2_indicator")
    lines = ["# Contribution 2: ensemble spread as an error indicator", "",
             "Ensemble deployment (mean of 5 seeds, flagged by their spread). captured@10: share of the total error "
             "in the 10% of samples with the highest spread (oracle: highest true error).", "",
             "| PDE | model | Spearman | AUROC (worst 10%) | captured@10 | oracle@10 | ensemble error | seed 0 error |",
             "|---|---|---|---|---|---|---|---|"]
    for p, d in r.items():
        for m in MODELS:
            if m in d:
                v = d[m]["ensemble"]
                lines.append(f"| {PDE_LABELS.get(p, p)} | {LABELS[m]} | {v['spearman']:.2f} | {v['auroc']:.2f} | "
                             f"{100 * v['captured@10']:.0f}% | {100 * v['oracle@10']:.0f}% | {v['error_mean']:.2e} | "
                             f"{d[m]['seed0_error_mean']:.2e} |")
    (OUT / "c2_indicator.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("figures/c2_indicator.md")


C3_PANELS = ("burgers_viscous", "kdv", "allen_cahn", "darcy")
FLAG_STYLE = {"error_indicator": ("-", "flag by seed spread"), "error_random": ("--", "flag at random"),
              "error_oracle": (":", "flag by true error (oracle)")}


def c3_hybrid():
    r = load("c3_hybrid")
    if not r:
        return
    F = r["fractions"]
    fig, axes = plt.subplots(1, len(C3_PANELS), figsize=(10.4, 2.7))
    for ax, p in zip(axes, C3_PANELS):
        d = r["pdes"][p]
        v = d["models"]["fno"]
        for key, (ls, _) in FLAG_STYLE.items():
            ax.plot(v["cost"], v[key], color=COLORS["fno"], linestyle=ls, linewidth=1.4,
                    marker=MARKERS["fno"] if key == "error_indicator" else None, markersize=3)
        for f, c, e in zip(F, v["cost"], v["error_indicator"]):
            if f in (0.1, 0.5):
                ax.annotate(f"{int(100 * f)}%", (c, e), textcoords="offset points", xytext=(4, 3), fontsize=6.5,
                            color=INK2)
        g = d["solver_grids"]
        ax.plot([x["throughput"] for x in g], [max(x["error"], 1e-8) for x in g], color=INK, marker="D",
                markersize=3.5, linewidth=0.8)
        for x in g:
            ax.annotate(str(x["n"]), (x["throughput"], max(x["error"], 1e-8)), textcoords="offset points",
                        xytext=(3, -8), fontsize=6, color=INK2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(PDE_LABELS[p], color=INK)
        ax.set_xlabel("seconds per query (batched)")
    axes[0].set_ylabel("mean relative $L^2$ error")
    handles = [plt.Line2D([], [], color=COLORS["fno"], linestyle=ls, label=lab) for ls, lab in FLAG_STYLE.values()] + \
              [plt.Line2D([], [], color=INK, marker="D", markersize=3.5, label="solver alone (grid size)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.text(0.5, -0.04, "FNO 5-seed ensemble; flagged queries go to the solver. Lines run from 0% to 100% flagged; "
             "labels mark 10% and 50%. Errors below 1e-8 drawn at 1e-8.", ha="center", color=INK2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "c3_hybrid")


FIGURES = [core_table, next_table, hard_table, e1_heatmap, e2_pareto, e3_resolution, e4_table, e5_rollouts,
           e6_data_efficiency, e7_spectral, darcy_resolution, fno_modes, wave_loss_table, c1_conservative,
           c2_indicator, c3_hybrid]

if __name__ == "__main__":
    only = set(sys.argv[1:])
    for f in FIGURES:
        if not only or f.__name__ in only:
            f()
