# R11 — Exact strict-sign decision

Ghassan Malkawi / AI Energy Measurement

The R11 solver-free sign rule applies only to two adjacent equal-duration integrated reads with a uniform nonnegative power bound, common positive gain, common bounded symmetric timing shift, and individually bounded additive errors. It checks consistency first and returns an exact compatible tie witness for each feasible unresolved case. No calibrated physical accuracy or live measurement savings is claimed.

Run `python -S code/verify_sign_certificate.py` from `r11/` for 4,278 constructed cases, including a finite rational grid and exact threshold boundary tests. The unchanged R10 hull implementation supplies the comparison. The optional `--r10-certificates` argument requires the private, authorized R10 observation-certificate file; it is not distributed in this repository. Neither gated original data nor source-derived certificates are published here. License and article metadata remain subject to author confirmation.
