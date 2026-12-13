# R10 — Matched energy-contrast analysis

Ghassan Malkawi / AI Energy Measurement

The code implements a conditional two-span energy contrast under common shift and positive gain uncertainty. `two_span_exact.py` is a standard-library-only exact rational specialization for adjacent equal-length spans with a uniform nonnegative power bound. `contrast.py` uses the protected general R06 region model and rational verification. `test_general.py` exercises constructed cases. No calibrated physical-measurement claim or live measurement savings is made.

For a constructed check, run `python code/test_general.py` with SciPy installed. For authorized reproduction, supply the frozen ML.ENERGY raw folder and acquisition manifest separately: `python code/run_r10.py --raw /path/to/raw --manifest /path/to/manifest.json --out results`, followed by `python code/summarize_r10.py results` and `python code/verify_r10.py --certificates results/CERTIFICATES.json --out results/VERIFICATION.json --synthetic`. Add `--flat` only for the temporary RUN_ID/results.json layout. Do not use Python -O. NumPy, pandas and SciPy are needed for numerical LP and replay. `python -S code/verify_r10.py` with the required certificate and output arguments verifies supplied certificates without the numerical LP solver.

The frozen data, acquisition manifest and source-derived results/certificates are not redistributed here. Obtain the original data through its provider under the applicable conditions. These files are project-authored code, not a completed article, calibrated sensor or deployed browser application. License and article-release metadata remain subject to author confirmation.
