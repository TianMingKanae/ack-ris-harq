# HARQ-ACK-Driven Blind Beamforming for Reconfigurable Intelligent Surfaces

Reference simulation code, per-channel numerical results, and figure-reproduction scripts for:

> Y.-H. Chen, "Configuring a Reconfigurable Intelligent Surface from HARQ Acknowledgements Alone," prepared for submission to *IEEE Wireless Communications Letters*.

## Repository Contents

- `sim/o5lib2.py`, `sim/o5cbg.py`, `sim/o5par2.py` — Finite-blocklength Chase-combining HARQ simulator for TB-level (`G = 1`) and CBG-level (`G > 1`) RIS blind beamforming, plus ACK-only, received-power, and CSI baselines.
- `sim/exp_*.py` — Tuning (`200` training channels) and evaluation (`1000` independent test channels) experiment drivers across all 30 TB scenarios, CBG isolation (`cbg_iso`, common 630-tuple pick-only grid), transfer, delay, theory checks (`theory_alpha.json`), and MAP baseline (`exp_e17.py`).
- `sim/results/*.json` & `sim/results/perchannel/*.npz` — Saved summary statistics and archived per-channel goodput vectors (`639` configurations verified in `sim/results/perchannel/ARCHIVE_CHECK.md`).
- `paper/make_paper_figs.py` — Reproduces the vector PDF and 300-dpi PNG figures in `paper/figs/` directly from `sim/results/*.json`.

## Setup

```bash
pip install -r requirements.txt
```

## Reproducing Manuscript Figures

```bash
python paper/make_paper_figs.py
```

Outputs `paper/figs/fig_goodput_vs_time.{pdf,png}` and `paper/figs/fig_cbg_vs_G.{pdf,png}` from the archived JSON results.

## Running Simulations

Run any experiment from inside `sim/` (note full 200/1000-channel sweeps use multiprocessing via `o5par2.py`):

```bash
cd sim
python exp_final.py
python exp_cbg_iso.py
python summarize2.py
```

## License

MIT License. See `LICENSE`.
