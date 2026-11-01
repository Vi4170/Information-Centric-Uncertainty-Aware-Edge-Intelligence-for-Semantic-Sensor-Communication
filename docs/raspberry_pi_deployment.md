# Raspberry Pi 5 deployment (preparation for real sensors)

Status: the edge runtime runs on the Pi and reproduces the offline results. The FSO link is still the
Task 44 **simulation**. No real sensor or laser hardware is connected.

## What runs on the device
`src/edge/runtime.py` scores one raw window at a time with the same modules the offline experiments use
(encoders, fusion head, novelty, uncertainty, relevance, temporal importance, canonical VoI engine,
message layer, simulated channel). It keeps two pieces of state between windows: the previous fused
representation (for temporal importance) and a pending list of BUFFERed or DEFERRED messages.

## Verified on the Pi (Raspberry Pi 5 Model B, 8 GB, Debian aarch64, Python 3.11.2)
- 240 real windows replayed per sensor combination; decisions and predicted classes match the
  offline Task 39 results in 100% of cases for all four configurations; scores agree to < 5e-7.
- Latency per window: about 14 ms (vibration only / +temperature), about 24 ms (with motor current).
- Peak memory 631 MB. No thermal throttling reported, but the CPU reached 79 C without a fan:
  use active cooling for sustained runs.
- This is a functional check, not an evaluation. The demo windows come from several splits.

## Set up
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-edge.txt   # pinned to the laptop versions
export MPLBACKEND=Agg                                                      # headless
```
Copy `src/`, `models/`, `data/processed/multimodal/multimodal_normalization_params.json`,
`data/processed/multimodal/multimodal_novelty_config.json` and (for the replay) `data/edge_demo/`.
Do not copy `data/raw` (35 GB). The git history is 5.7 GiB because of committed result files, so do not
clone it onto the Pi; copy the folders above instead.

## Replay
```bash
python -m src.edge.make_demo_windows          # laptop only: needs the raw KAIST recordings
python -m src.edge.runtime --windows data/edge_demo/windows.npz --config vibration_only --channel CLEAR
```

## Needed before real sensors
- Acquisition code that delivers windows in the layout the runtime expects: vibration (2048, 4) in the
  Task 32 channel order, motor current (about 2049, 3), temperature as the per-window mean of the two
  housing thermocouples. Sampling rates and units must match the KAIST rig, or the normalisation and the
  models do not apply.
- A real transmitter replacing the simulated `transmit` step, and a policy for how long BUFFERed /
  DEFERRED messages may wait (the pending list is capped and counts any overflow).
- Calibration: models, relevance values and VoI weights come from lab data. New hardware needs its own
  check before any claim.
