# E4 physical consistency (test set, n = 128, mean over samples, mean over seeds)

| PDE | metric | exact | FNO | DeepONet | U-Net |
|---|---|---|---|---|---|
| Burgers (viscous) | mean drift | 0.0e+00 | 1.02e-04 | 1.54e-05 | 1.57e-04 |
| Burgers (viscous) | overshoot | 0.0e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| Burgers (viscous) | share overshooting >1% | 0.0e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| Burgers (viscous) | TV excess | 0.0e+00 | 5.10e-05 | -1.32e-03 | 2.86e-05 |
| Burgers (viscous) | share with TV increase | 0.0e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| Burgers (inviscid) | mean drift | 0.0e+00 | 1.06e-03 | 9.14e-03 | 8.26e-04 |
| Burgers (inviscid) | overshoot | 3.3e-05 | 1.40e-02 | 7.33e-02 | 7.93e-03 |
| Burgers (inviscid) | share overshooting >1% | 0.0e+00 | 3.26e-01 | 6.03e-01 | 1.88e-01 |
| Burgers (inviscid) | TV excess | 0.0e+00 | 5.17e-02 | 3.32e-01 | 3.31e-02 |
| Burgers (inviscid) | share with TV increase | 5.0e-03 | 3.65e-01 | 5.82e-01 | 3.46e-01 |
| KdV | mean drift | 0.0e+00 | 2.19e-04 | 2.69e-03 | 2.05e-04 |
| KdV | $L^2$-norm drift | 0.0e+00 | 2.48e-04 | 4.75e-03 | 2.40e-04 |
| Heat | mean drift | 0.0e+00 | 5.74e-05 | 4.99e-06 | 1.20e-04 |
| Heat | overshoot | 0.0e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| Heat | share overshooting >1% | 0.0e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| Heat | TV excess | 0.0e+00 | 1.79e-05 | 5.29e-06 | 1.31e-05 |
| Heat | share with TV increase | 0.0e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| Advection | mean drift | 0.0e+00 | 4.44e-04 | 7.99e-05 | 7.93e-05 |
| Advection | $L^2$-norm drift | 0.0e+00 | 1.05e-03 | 2.04e-03 | 1.81e-04 |
| Advection | overshoot | 1.9e-03 | 1.88e-03 | 1.88e-03 | 1.60e-03 |
| Advection | share overshooting >1% | 3.8e-02 | 4.00e-02 | 4.22e-02 | 2.44e-02 |
| Allen-Cahn | overshoot | 0.0e+00 | 0.00e+00 | 1.93e-06 | 0.00e+00 |
| Allen-Cahn | energy error | 0.0e+00 | 1.95e-04 | 2.73e-03 | 2.05e-04 |
| Allen-Cahn | share with energy increase | 0.0e+00 | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| NLS | mass drift | 0.0e+00 | 1.61e-02 | 1.71e-01 | 3.29e-03 |
| NLS | Hamiltonian drift | 0.0e+00 | 5.64e-02 | 1.60e-01 | 3.43e-02 |
