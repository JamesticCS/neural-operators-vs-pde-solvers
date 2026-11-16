# Contribution 2: ensemble spread as an error indicator

Ensemble deployment (mean of 5 seeds, flagged by their spread). captured@10: share of the total error in the 10% of samples with the highest spread (oracle: highest true error).

| PDE | model | Spearman | AUROC (worst 10%) | captured@10 | oracle@10 | ensemble error | seed 0 error |
|---|---|---|---|---|---|---|---|
| Burgers (viscous) | FNO | 0.86 | 0.94 | 26% | 30% | 5.40e-04 | 6.82e-04 |
| Burgers (viscous) | DeepONet | 0.91 | 0.98 | 27% | 28% | 6.73e-03 | 1.22e-02 |
| Burgers (viscous) | U-Net | 0.93 | 0.97 | 33% | 36% | 6.08e-04 | 9.42e-04 |
| Burgers (inviscid) | FNO | 0.81 | 0.93 | 23% | 26% | 1.97e-02 | 2.20e-02 |
| Burgers (inviscid) | DeepONet | 0.89 | 0.96 | 18% | 19% | 1.31e-01 | 1.60e-01 |
| Burgers (inviscid) | U-Net | 0.82 | 0.96 | 27% | 31% | 8.58e-03 | 1.16e-02 |
| KdV | FNO | 0.86 | 0.95 | 31% | 35% | 9.08e-04 | 1.22e-03 |
| KdV | DeepONet | 0.79 | 0.92 | 23% | 28% | 1.54e-02 | 2.51e-02 |
| KdV | U-Net | 0.91 | 0.97 | 27% | 29% | 1.04e-03 | 1.66e-03 |
| Heat | FNO | 0.86 | 0.97 | 39% | 42% | 3.00e-04 | 4.09e-04 |
| Heat | DeepONet | 0.86 | 0.97 | 28% | 29% | 1.04e-03 | 2.23e-03 |
| Heat | U-Net | 0.92 | 0.99 | 34% | 35% | 2.72e-04 | 4.95e-04 |
| Advection | FNO | 0.96 | 0.97 | 36% | 38% | 2.30e-02 | 2.44e-02 |
| Advection | DeepONet | 0.96 | 0.99 | 39% | 41% | 1.93e-02 | 2.16e-02 |
| Advection | U-Net | 0.99 | 1.00 | 44% | 44% | 7.75e-03 | 6.41e-03 |
| Wave | FNO | 0.97 | 0.97 | 31% | 33% | 1.47e-01 | 1.54e-01 |
| Wave | DeepONet | 0.92 | 0.94 | 22% | 25% | 2.73e-01 | 2.97e-01 |
| Wave | U-Net | 0.93 | 0.98 | 28% | 29% | 5.75e-03 | 8.34e-03 |
| Allen-Cahn | FNO | 0.92 | 0.98 | 33% | 34% | 3.81e-04 | 5.85e-04 |
| Allen-Cahn | DeepONet | 0.92 | 0.97 | 28% | 30% | 4.82e-03 | 8.57e-03 |
| Allen-Cahn | U-Net | 0.95 | 0.98 | 41% | 42% | 3.12e-04 | 4.52e-04 |
| NLS | FNO | 0.93 | 0.95 | 28% | 31% | 5.40e-02 | 6.29e-02 |
| NLS | DeepONet | 0.67 | 0.79 | 14% | 17% | 3.74e-01 | 4.79e-01 |
| NLS | U-Net | 0.96 | 0.99 | 31% | 31% | 6.11e-02 | 7.60e-02 |
| Darcy 2D | FNO | 0.83 | 0.82 | 17% | 21% | 1.01e-02 | 1.19e-02 |
| Darcy 2D | DeepONet | 0.82 | 0.87 | 15% | 17% | 3.28e-02 | 3.73e-02 |
| Darcy 2D | U-Net | 0.72 | 0.86 | 14% | 20% | 5.61e-03 | 6.36e-03 |
| Kuramoto-Sivashinsky | FNO | 0.91 | 0.98 | 26% | 27% | 2.15e-04 | 3.18e-04 |
| Kuramoto-Sivashinsky | DeepONet | 0.88 | 0.95 | 22% | 25% | 1.35e-03 | 2.37e-03 |
| Kuramoto-Sivashinsky | U-Net | 0.80 | 0.91 | 22% | 25% | 2.56e-04 | 4.40e-04 |
| Gray-Scott 2D | FNO | 0.92 | 0.92 | 20% | 23% | 5.45e-04 | 7.33e-04 |
| Gray-Scott 2D | DeepONet | 0.95 | 0.91 | 14% | 15% | 1.72e-01 | 2.01e-01 |
| Gray-Scott 2D | U-Net | 0.75 | 0.93 | 24% | 30% | 3.44e-04 | 3.17e-04 |
