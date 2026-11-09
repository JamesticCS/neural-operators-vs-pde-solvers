# Core test error (relative L2, n = 128): mean over seeds of the per-run mean ± seed std

| PDE | FNO | DeepONet | U-Net | FNO, 64 modes (post hoc) |
|---|---|---|---|---|
| Burgers (viscous) | 7.00e-04 (5 seeds, ±3e-05) | 1.18e-02 (5 seeds, ±3e-04) | 9.67e-04 (5 seeds, ±3e-05) | 5.88e-04 (3 seeds, ±4e-05) |
| Burgers (inviscid) | 2.18e-02 (5 seeds, ±3e-04) | 1.60e-01 (5 seeds, ±6e-04) | 1.12e-02 (5 seeds, ±4e-04) | 1.60e-02 (3 seeds, ±6e-04) |
| KdV | 1.29e-03 (5 seeds, ±4e-05) | 2.46e-02 (5 seeds, ±4e-04) | 1.60e-03 (5 seeds, ±6e-05) | 1.25e-03 (3 seeds, ±2e-05) |
| Heat | 4.22e-04 (5 seeds, ±2e-05) | 2.18e-03 (5 seeds, ±9e-05) | 4.91e-04 (5 seeds, ±3e-05) | 2.99e-04 (3 seeds, ±7e-06) |
| Advection | 2.38e-02 (5 seeds, ±8e-04) | 2.14e-02 (5 seeds, ±1e-04) | 9.32e-03 (5 seeds, ±4e-03) | 2.87e-04 (3 seeds, ±7e-06) |
| Wave | 1.51e-01 (5 seeds, ±5e-03) | 3.06e-01 (5 seeds, ±1e-02) | 8.41e-03 (5 seeds, ±2e-03) | 3.03e-03 (3 seeds, ±5e-06) |

FNO uses the pre-declared 16 Fourier modes. The last column is a post hoc ablation (experiments/GATES.md): on advection and wave the ranking is decided by the mode cutoff. The data are band-limited to k <= 63, so 64 modes contain these linear solution operators exactly, and only FNO was given a capacity sweep.
