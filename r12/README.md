# R12 — Counter geometry and measurement-contract admission

Ghassan Malkawi / AI Energy Measurement

This project-authored audit compares adjacent increments of recorded cumulative-energy telemetry with trapezoidal integrals of reported power on the same logged endpoints. It checks exact logged duration equality, support and original-byte integrity. It does not qualify physical timing, calibration, or a GPU-board reference.

To reproduce with the authorized, separately obtained R01 private archive:

```bash
python code/counter_geometry.py --archive /path/to/AI_Energy_Measurement_R01_Complete.zip --out results
```

Requires Python 3.11+ with NumPy and pandas. Do not run with `-O`. The analysis verifies the frozen archive and all selected source CSV checksums. Original data and source-derived tables are not redistributed here. The R11 exact sign rule remains conditional on its declared integrated-read model. Publication and license metadata are pending author confirmation.
