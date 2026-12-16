# Raspberry Pi 5 deployment (preparation for real sensors)

Status: the edge runtime runs on the Pi and reproduces the offline results. The FSO link is still the
Task 44 **simulation**. No real sensor or laser hardware is connected.

## What runs on the device
`src/edge/runtime.py` scores one raw window at a time with the same modules the offline experiments use
(encoders, fusion head, novelty, uncertainty, relevance, temporal importance, canonical VoI engine,
message layer, simulated channel). It keeps two pieces of state between windows: the previous fused
representation (for temporal importance) and a pending list of BUFFERed or DEFERRED messages. The list
is in memory unless a durable queue is attached (next section).

## Durable message queue (Task 52)
`src/communication/message_queue.py` keeps undelivered messages in one SQLite file. Turn it on with
`--queue-db data/edge_queue/messages.sqlite3`, or `EdgeRuntime(..., queue=MessageQueue(path))`. Without it
the runtime behaves as before: messages are lost with the process.
- A message is on disk before it is sent. It leaves the queue when the channel reports DELIVERED,
  or becomes FAILED after 8 unacknowledged sends (backoff 1 s, 2 s, 4 s ... up to 300 s). DELAYED is
  not a confirmation, so the message is sent again.
  A link that is down does not use up attempts.
- Delivery is **at least once**: a crash while sending can send a message twice. A receiver must ignore
  ids it already has (`message_id()`).
- `service_queue()` retries SUMMARY/TRANSMIT messages and must be called regularly (the replay does).
  BUFFER messages stay held until `retry_pending()` releases them, or a `BufferPolicy` does (below).
- At most 10,000 undelivered messages and a 64 MB file. When full, the lowest-VoI message is dropped
  (or, with `OverflowPolicy.REJECT_NEW`, the new one). Each drop is counted in `stats()`; the last 1,000
  are listed by `drops()`.
- **Buffer management (Task 54)**, on in the continuous service, otherwise `MessageQueue(path, buffer=BufferPolicy())`:
  - SUMMARY/TRANSMIT first, highest VoI first. After an outage they are retried at once, not after the backoff.
  - BUFFER messages are sent only on a CLEAR link, when no SUMMARY/TRANSMIT message is ready: at most one per
    second, highest VoI first, then oldest first. Missed seconds are not made up for.
  - BUFFER messages expire after 15 minutes in the queue, SUMMARY/TRANSMIT never. Only time with the queue open
    counts, also across restarts; the clock of the Pi is not used. An expired message is never sent.
  - `stats()` counts `released`, `expired` and `important_dropped` (SUMMARY/TRANSMIT lost to a full queue, also
    logged as an error). One per second and 15 minutes are engineering defaults from the demo run, not validated values.
  - Files of the Task 52 format are upgraded when opened; older code then refuses them.
- One process per queue (`*.lock`). Damaged files are first copied unchanged to `*.corrupt-N`; then every
  message that passes its checksum is restored before the queue opens. `stats()["recoveries"]` reports
  recovered, skipped and unrecoverable counts. `unrecoverable` is null when it cannot be known, and
  `unrecoverable_is_estimate` is true when the counters were affected too. The copies are never deleted
  automatically. Damage to only the very last write looks like a normal power cut: it is logged, not recovered.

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

## Continuous service (Task 53)
`src/edge/service.py` runs the same runtime without end under systemd. **Its input is simulated**: it
replays the saved demo windows in a loop, one per 80 ms. Message ids contain `simulated`.
- Start: the queue is opened and recovered first, then the models are loaded, then systemd is told READY.
- `systemctl stop` (SIGTERM) or Ctrl+C: the current window is finished, every message is on disk, the
  queue is closed. BUFFER messages and their remaining lifetime survive restarts. They are sent or expire
  as described under buffer management, and the totals are logged every minute.
- systemd restarts it after a crash or when no window is finished for 60 s, waiting 5 s up to 5 min. It does
  not restart after a wrong configuration (exit 78).
- A second instance on the same queue is refused. One that uses another queue file is not.
- Do not leave it running for long with the demo input: the SD card is written all the time.

Install (not enabled at boot unless you run the `enable` line):
```bash
mkdir -p ~/semantisense/data/edge_queue
sudo cp ~/semantisense/deploy/semantisense@.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start semantisense@$USER
systemctl status semantisense@$USER          # logs: journalctl -u semantisense@$USER
sudo systemctl stop semantisense@$USER
sudo systemctl enable semantisense@$USER     # optional: start at every boot; undo with disable
```
Remove: `sudo systemctl disable --now semantisense@$USER`, delete the file, `sudo systemctl daemon-reload`.

## Needed before real sensors
- Acquisition code that delivers windows in the layout the runtime expects: vibration (2048, 4) in the
  Task 32 channel order, motor current (about 2049, 3), temperature as the per-window mean of the two
  housing thermocouples. Sampling rates and units must match the KAIST rig, or the normalisation and the
  models do not apply.
- A real transmitter replacing the simulated `transmit` step, which also reports whether the link is CLEAR,
  and a release rate and lifetime for BUFFER messages chosen for that link.
- Calibration: models, relevance values and VoI weights come from lab data. New hardware needs its own
  check before any claim.
