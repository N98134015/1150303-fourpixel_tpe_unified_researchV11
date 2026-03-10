# Security metrics upgrade (backwards compatible)

This patch adds **new security diagnostics** while keeping all existing CSV columns unchanged.

## 1) What stays unchanged
- `hist_chi_square` and `hist_chi_pvalue` are computed exactly as before via `histogram_chi_square_u8(...)`.
  - Cipher preview (`uint8`) is converted to grayscale by per-pixel channel mean: `gray = round(mean(R,G,B))`.
  - A 256-bin histogram is built on values `[0..255]`.
  - Pearson χ² goodness-of-fit is computed against the uniform expected count `E_i = N/256`.
  - Degrees of freedom: `df = 255`.
  - Legacy p-value is computed as `1 - CDF`, which can underflow to `0.0` for huge χ².

## 2) What is added
### (A) Readable GOF outputs (derived from χ²)
Additional columns are produced without changing the legacy fields:
- `hist_chi_df`, `hist_chi_n`
- `hist_chi_reduced` (χ²/df)
- `hist_chi_ln_p`, `hist_chi_log10_p`, `hist_chi_neglog10_p`

The log p-values are computed using `chi2.logsf`. If SciPy returns `-inf` (extreme tail), an optional `mpmath` fallback computes a finite log p-value.

### (B) Byte-level uniform GOF on the **raw cipher**
New columns:
- `hist_byte_chi_square`, `hist_byte_chi_pvalue`
- `hist_byte_df`, `hist_byte_n`, `hist_byte_reduced`
- `hist_byte_ln_p`, `hist_byte_log10_p`, `hist_byte_neglog10_p`

Definition:
- The raw cipher array is viewed as a flat `uint8` byte stream (for `int16` ciphertext, this uses the 2's-complement byte layout).
- A 256-bin histogram on bytes is tested against uniform using Pearson χ² GOF.

### (C) Plain-vs-cipher histogram distance (NOT a p-value)
New columns (computed on grayscale 256-bin *probability* histograms):
- `plain_cipher_chi2_dist` (symmetric χ² distance)
- `plain_cipher_js_div` (Jensen-Shannon divergence, base-2)
- `plain_cipher_tv` (total variation distance)

These quantify how much the ciphertext histogram differs from the plaintext histogram.

## 3) Modified scripts
- `fourpixel_tpe/metrics.py`: adds the new metric helpers.
- `experiments/run_comprehensive_experiment.py`: writes new columns into `security.csv`/`security_mean.csv`.
- `experiments/plot_security_figures.py`: plots the new columns and updates plot titles to clearly state each metric definition.
- `fourpixel_tpe/cli.py`: prints the new metrics in `cmd_eval`.
