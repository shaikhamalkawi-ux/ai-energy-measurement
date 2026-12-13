# AI Energy Measurement

Research by Ghassan Malkawi.

## R09: Recorded-window sensitivity

The `r09/` folder contains project-authored numerical analysis and synthetic verification scripts for the multiscale comparison of recorded power channels. The continuous-shift diagnostic uses piecewise-linear recorded traces; it is not a calibrated physical-energy certificate.

```bash
cd r09
python verify_window_audit.py
python window_audit.py --raw /path/to/authorized/raw --manifest /path/to/frozen/ACQUISITION_MANIFEST.json --out results
```

Python with NumPy and pandas is required. The real-data script requires the separately acquired authorized ML.ENERGY benchmark-v3 files and acquisition manifest. It checks original sizes and SHA-256 hashes. No third-party raw records, private correspondence, credentials, or restricted model prompts and outputs are distributed here. The project master archive and derived evidence remain private pending redistribution review. License and article-release metadata remain subject to author confirmation. This is an initial research-code release, not a completed article or deployed application.
