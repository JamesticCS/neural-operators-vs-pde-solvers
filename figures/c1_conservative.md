# Contribution 1: test error before and after projecting onto conserved quantities (one step)

Mean over seeds; change in percent. Drift: model's invariant error (means: fraction of RMS; norms and mass: fraction of the initial value).

| PDE | invariants | model | error | projected | change | drift |
|---|---|---|---|---|---|---|
| Advection | mean+l2 | FNO | 2.383e-02 | 2.382e-02 | -0.0% | 4.4e-04, 2.1e-03 |
| Advection | mean+l2 | DeepONet | 2.144e-02 | 2.132e-02 | -0.6% | 8.0e-05, 4.1e-03 |
| Advection | mean+l2 | U-Net | 9.319e-03 | 9.318e-03 | -0.0% | 7.9e-05, 3.6e-04 |
| Heat | mean | FNO | 4.220e-04 | 4.149e-04 | -1.7% | 4.0e-05 |
| Heat | mean | DeepONet | 2.182e-03 | 2.182e-03 | -0.0% | 3.6e-06 |
| Heat | mean | U-Net | 4.909e-04 | 4.663e-04 | -5.0% | 8.3e-05 |
| Wave | wave | FNO | 1.509e-01 | 1.509e-01 | -0.0% | 6.7e-03 |
| Wave | wave | DeepONet | 3.064e-01 | 3.062e-01 | -0.1% | 2.8e-02 |
| Wave | wave | U-Net | 8.409e-03 | 8.394e-03 | -0.2% | 1.2e-03 |
| Burgers (viscous) | mean | FNO | 7.002e-04 | 6.874e-04 | -1.8% | 6.9e-05 |
| Burgers (viscous) | mean | DeepONet | 1.183e-02 | 1.183e-02 | -0.0% | 1.0e-05 |
| Burgers (viscous) | mean | U-Net | 9.667e-04 | 9.449e-04 | -2.3% | 1.0e-04 |
| Burgers (inviscid) | mean | FNO | 2.183e-02 | 2.179e-02 | -0.2% | 9.0e-04 |
| Burgers (inviscid) | mean | DeepONet | 1.599e-01 | 1.594e-01 | -0.4% | 8.0e-03 |
| Burgers (inviscid) | mean | U-Net | 1.123e-02 | 1.117e-02 | -0.5% | 7.1e-04 |
| KdV | mean+l2 | FNO | 1.285e-03 | 1.219e-03 | -5.1% | 2.2e-04, 5.0e-04 |
| KdV | mean+l2 | DeepONet | 2.464e-02 | 2.364e-02 | -4.1% | 2.7e-03, 9.5e-03 |
| KdV | mean+l2 | U-Net | 1.603e-03 | 1.550e-03 | -3.3% | 2.0e-04, 4.8e-04 |
| NLS | mass | FNO | 6.185e-02 | 6.123e-02 | -1.0% | 1.6e-02 |
| NLS | mass | DeepONet | 4.861e-01 | 4.935e-01 | +1.5% | 1.7e-01 |
| NLS | mass | U-Net | 7.432e-02 | 7.439e-02 | +0.1% | 3.3e-03 |
