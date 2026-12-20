# Trajectories

Raw agent trajectories are not redistributed in this repository. The reproducible record of the
RSI loop is:

- `../rsi_loop/reports/performance.md` — diagnosis, parameter diff, gate table, budget and cleanup.
- `../rsi_loop/results/summary.json` — machine-readable metrics and job ids.
- `../rsi_loop/runs/iter1-2xh100-tp2-fp8-opt1/` — job specs and raw benchmark summary.

Reproduce the deliverables offline with `bash ../solve.sh` (writes to `/output` by default), then
validate with `python3 tests/verify.py --output-dir /output`.
