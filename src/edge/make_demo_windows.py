"""Build a small replay file of REAL raw windows for testing the edge runtime on a device.

Needs the raw KAIST recordings (laptop only). Stores UNNORMALISED windows, so the
runtime does the full normalise -> encode -> fuse path, plus each window's identity.
The windows are consecutive from window 0 of each condition so temporal importance
sees the same previous-window pairs as the offline run.

This is a functional check of the deployment, not an evaluation: the default
conditions come from different splits and nothing here is a test result.
"""

from __future__ import annotations

import argparse
import os
from typing import List

import numpy as np

from src.multimodal_pipeline import observation_schema as schema
from src.multimodal_pipeline import preprocessing as pp

DEFAULT_CONDITIONS = ("0Nm_Normal", "2Nm_BPFI_30", "4Nm_Misalign_05", "2Nm_BPFO_03")
DEFAULT_OUT = os.path.join("data", "edge_demo", "windows.npz")


def build(conditions: List[str], windows_per_condition: int, out_path: str) -> str:
    cols = {k: [] for k in ("observation_id", "condition_code", "window_index", "vibration", "current",
                            "temperature_mean", "has_current", "has_temperature")}
    for code in conditions:
        row = pp.get_condition_row(code)
        Xv, mv = pp.build_vibration_windows_for_condition(row, normalization=None)
        n = min(windows_per_condition, len(Xv))

        try:
            Xc, mc = pp.build_motor_current_windows_for_condition(row, normalization=None)
            cur = dict(zip(mc["observation_id"], Xc))
        except pp.CorruptRawFileError:
            cur = {}
        try:
            Xt, mt = pp.build_temperature_features_for_condition(row, normalization=None)
            tmp = dict(zip(mt["observation_id"], Xt))
        except pp.CorruptRawFileError:
            tmp = {}

        current_shape = next(iter(cur.values())).shape if cur else (2049, 3)
        for i in range(n):
            oid = mv["observation_id"].iloc[i]
            cols["observation_id"].append(oid)
            cols["condition_code"].append(code)
            cols["window_index"].append(i)
            cols["vibration"].append(Xv[i].astype(np.float32))
            cols["has_current"].append(oid in cur)
            cols["current"].append(cur[oid].astype(np.float32) if oid in cur else np.zeros(current_shape, np.float32))
            cols["has_temperature"].append(oid in tmp)
            cols["temperature_mean"].append(tmp[oid].astype(np.float32) if oid in tmp else np.zeros(2, np.float32))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, **{k: np.asarray(v) for k, v in cols.items()})
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--windows-per-condition", type=int, default=60)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    path = build(args.conditions, args.windows_per_condition, args.out)
    print(f"Saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
