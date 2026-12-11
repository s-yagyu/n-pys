# Reference results

`manuscript_values_v3.2.csv` lists the values reported in the revised manuscript for the 250 spectra in `sample_data/` (Au: 10 continuous measurements; HF-treated Si NL, PL, PH, NH: measurements 1–60). They were obtained with version 3.2 (`de_seed=0`) as follows:

1. `datconv.AdvAcConv` reads each `.dat` file. The whole measured range (3.8–6.2 eV, N = 49) is used.
2. `rk_pys_roi.pys_roi(x, y, plot=False, rollback_bps=0, dw_threshold=0.0, spike_threshold_z=10.0)` gives the initial threshold and background (`th0` = onset, `bg0` = max(0, background)).
3. `OneOverNScanFitter(x, y).fit(n_min=0.5, n_max=4.0, n_step=0.01, th0=th0, bg0=bg0)` gives the result with the minimum AIC.

| Column | Meaning |
|---|---|
| `sample_data_folder`, `file` | Location of the spectrum: `sample_data/<sample_data_folder>/<file>.dat` |
| `sample`, `no` | Sample (Au, NL, PL, PH, NH) and measurement number in the series |
| `N` | Number of data points |
| `n`, `I_th` | Effective exponent and threshold (eV) |
| `DW`, `RMR`, `NMAE`, `dR2` | Durbin–Watson statistic; RMR = (RMSE/MAE)/√(π/2), which is 1 for Gaussian residuals; NMAE = MAE/mean(Y) (fraction, not %); ΔR² |
| `AIC` | AIC of the selected fit |
| `PdN` | P × Δn (Δn = 0.01) |
| `fallbacks` | Number of the 351 fits of the scan that used the `differential_evolution` fallback |

The values are reproduced exactly on the computer used for the manuscript. On other computers, small differences can occur; see "Version history and reproducibility" in the main README.
