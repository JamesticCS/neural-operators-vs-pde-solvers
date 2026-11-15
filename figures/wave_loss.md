# Wave: training loss over [u, u_t] flattened (core) vs each channel weighted equally (post hoc)

Test relative L2 (n = 128), mean over seeds 0-2 ± seed std. The flat metric is dominated by u_t.

| model | loss | flat | u | u_t |
|---|---|---|---|---|
| FNO | core | 1.54e-01 ± 5e-03 | 8.81e-02 ± 6e-03 | 1.54e-01 ± 5e-03 |
| FNO | per-channel | 1.70e-01 ± 5e-03 | 1.87e-02 ± 4e-04 | 1.70e-01 ± 5e-03 |
| DeepONet | core | 3.08e-01 ± 1e-02 | 4.80e-01 ± 6e-02 | 3.07e-01 ± 1e-02 |
| DeepONet | per-channel | 2.26e-01 ± 2e-02 | 4.04e-02 ± 7e-03 | 2.26e-01 ± 2e-02 |
| U-Net | core | 9.04e-03 ± 2e-03 | 3.11e-02 ± 6e-03 | 8.90e-03 ± 2e-03 |
| U-Net | per-channel | 2.31e-02 ± 1e-02 | 3.91e-03 ± 2e-03 | 2.32e-02 ± 1e-02 |
