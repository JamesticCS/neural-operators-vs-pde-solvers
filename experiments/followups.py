"""Follow-ups to the post hoc ablations (experiments/followups.yaml), each beside its reference.

1. U-Net on advection at lr 1e-3 and 3.3e-3 vs the core lr 1e-2.
2. Wave, FNO-64 with the per-channel loss vs FNO-64 with the core loss and FNO-16 with each loss.
3. DeepONet on wave at lr 1e-3 and 9e-3 vs the core lr 3e-3.

Same protocol as experiments/ablations.py: test split at n = 128, mean per-sample relative L2,
seeds 0-2, flat metric plus per channel for wave. Writes experiments/results/followups.json.

    python experiments/followups.py
"""

from __future__ import annotations

from pdebench.analysis import by_cell, predict_cached, rel_l2, runs, save, seed_stats

SEEDS = (0, 1, 2)


def errors(ckpt: str, pde: str) -> dict:
    pred, true = predict_cached(ckpt, pde)
    out = {"flat": float(rel_l2(pred, true).mean())}
    if true.shape[1] > 1:
        for c in range(true.shape[1]):
            out[f"ch{c}"] = float(rel_l2(pred[:, c], true[:, c]).mean())
    return out


def stats(jobs: list[dict], pde: str) -> dict:
    per = [errors(j["out"], pde) for j in sorted(jobs, key=lambda j: j["seed"])]
    return {k: seed_stats([s[k] for s in per]) for k in per[0]}


def main():
    core = by_cell(runs("experiments/train_core.yaml"))
    fu = runs("experiments/followups.yaml")
    modes = runs("experiments/fno_modes.yaml")
    pcl = by_cell(runs("experiments/wave_loss.yaml"))

    def pick(jobs, **kw):
        return [j for j in jobs if j["seed"] in SEEDS and all(j.get(k) == v for k, v in kw.items())]

    rows = {
        "advection_unet": {
            "lr 1e-2 (core)": (pick(core[("advection", "unet")]), "advection"),
            "lr 3.3e-3": (pick(fu, pde="advection", tag="lr3e-03"), "advection"),
            "lr 1e-3": (pick(fu, pde="advection", tag="lr1e-03"), "advection"),
        },
        "wave_fno_loss_by_modes": {
            "16 modes, core loss": (pick(core[("wave", "fno")]), "wave"),
            "16 modes, per-channel": (pick(pcl[("wave", "fno")]), "wave"),
            "64 modes, core loss": ([j for j in modes if j["pde"] == "wave" and j["model_kwargs"]["modes"] == 64], "wave"),
            "64 modes, per-channel": (pick(fu, pde="wave", tag="m64_pcl"), "wave"),
        },
        "wave_deeponet": {
            "lr 1e-3": (pick(fu, pde="wave", tag="lr1e-03"), "wave"),
            "lr 3e-3 (core)": (pick(core[("wave", "deeponet")]), "wave"),
            "lr 9e-3": (pick(fu, pde="wave", tag="lr9e-03"), "wave"),
        },
    }
    res = {}
    for name, cells in rows.items():
        print(f"\n{name}")
        res[name] = {}
        for label, (jobs, pde) in cells.items():
            assert len(jobs) == len(SEEDS), (name, label, len(jobs))
            s = stats(jobs, pde)
            res[name][label] = s
            print(f"  {label:24s}" + "".join(f"  {k} {v['mean']:.2e} +- {v['std']:.1e}" for k, v in s.items()), flush=True)
    res["wave_channels"] = ["u", "u_t"]
    print("wrote", save("followups", res))


if __name__ == "__main__":
    main()
