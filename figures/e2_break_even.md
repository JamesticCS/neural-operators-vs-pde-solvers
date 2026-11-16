# E2 break-even: queries needed before data generation + training pay off

GPU surrogate against the cheapest solver grid that is at least as accurate. Offline cost = train + val data generation + training (seed 0). '-' = surrogate not faster.

| PDE | model | error | offline (s) | matched solver n | queries, one at a time | queries, batched |
|---|---|---|---|---|---|---|
| Advection | FNO | 2.57e-02 | 520 | 64 | - | - |
| Advection | DeepONet | 2.30e-02 | 226 | 64 | - | - |
| Advection | U-Net | 9.95e-03 | 899 | 128 | - | - |
| Heat | FNO | 4.30e-04 | 433 | 128 | - | - |
| Heat | DeepONet | 2.24e-03 | 231 | 128 | - | - |
| Heat | U-Net | 5.34e-04 | 930 | 128 | - | - |
| Wave | FNO | 1.27e-01 | 474 | 128 | - | - |
| Wave | DeepONet | 2.74e-01 | 209 | 64 | - | - |
| Wave | U-Net | 7.66e-03 | 932 | 128 | - | - |
| Burgers (viscous) | FNO | 6.58e-04 | 570 | 128 | - | 1.08e+07 |
| Burgers (viscous) | DeepONet | 1.13e-02 | 385 | 64 | - | 2.99e+07 |
| Burgers (viscous) | U-Net | 8.86e-04 | 950 | 128 | - | 5.13e+07 |
| Burgers (inviscid) | FNO | 2.26e-02 | 1918 | 256 | - | 2.87e+07 |
| Burgers (inviscid) | DeepONet | 1.60e-01 | 1540 | 64 | - | 2e+09 |
| Burgers (inviscid) | U-Net | 1.13e-02 | 2222 | 512 | - | 9.99e+06 |
| KdV | FNO | 1.23e-03 | 709 | 64 | - | 7.2e+06 |
| KdV | DeepONet | 2.29e-02 | 459 | 64 | 4.35e+06 | 3.91e+06 |
| KdV | U-Net | 1.49e-03 | 1107 | 64 | - | 1.7e+07 |
| Allen-Cahn | FNO | 5.64e-04 | 632 | 128 | 8.22e+04 | 5.74e+05 |
| Allen-Cahn | DeepONet | 8.78e-03 | 502 | 64 | 1.17e+05 | 7.27e+05 |
| Allen-Cahn | U-Net | 4.53e-04 | 891 | 128 | 1.38e+05 | 8.36e+05 |
| NLS | FNO | 5.71e-02 | 2046 | 64 | - | 1.56e+07 |
| NLS | DeepONet | 4.76e-01 | 1932 | 64 | 9.89e+06 | 1.29e+07 |
| NLS | U-Net | 7.18e-02 | 2324 | 64 | - | 2.4e+07 |
| Darcy 2D | FNO | 1.16e-02 | 9532 | 64 | 1.31e+06 | 9.57e+06 |
| Darcy 2D | DeepONet | 3.80e-02 | 8938 | 32 | - | 4.67e+07 |
| Darcy 2D | U-Net | 6.19e-03 | 9456 | 64 | 8.39e+05 | 1.03e+07 |
