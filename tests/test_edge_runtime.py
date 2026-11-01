"""Tests for the single-window edge runtime.

The parity test replays REAL saved windows (data/edge_demo/windows.npz, built on a
machine with the raw KAIST data by src.edge.make_demo_windows) and requires the same
decisions as the offline Task 39 results. It is skipped where that file is absent.
"""

import os

import numpy as np
import pandas as pd
import pytest

from src.communication.fso_channel import DEGRADED, UNAVAILABLE
from src.edge.runtime import NO_VOI_DECISION_ACTION, EdgeRuntime, replay
from src.multimodal_pipeline.voi_integration import VOI_INTEGRATION_RESULTS_CSV_PATH, UNDEFINED_RELEVANCE_DECISION

DEMO = os.path.join("data", "edge_demo", "windows.npz")
needs_demo = pytest.mark.skipif(not os.path.exists(DEMO), reason="demo windows not present")


@pytest.fixture(scope="module")
def runtime():
    return EdgeRuntime("vibration_only")


@needs_demo
def test_replay_matches_offline_task39_results():
    out = replay(DEMO, "vibration_only", "CLEAR", None, None)
    rec = pd.DataFrame(out["records"]).set_index("observation_id")
    ref = pd.read_csv(VOI_INTEGRATION_RESULTS_CSV_PATH)
    ref = ref[ref.fusion_config == "vibration_only"].set_index("observation_id")
    joined = rec.join(ref[["predicted_class", "novelty", "voi_score", "decision"]], rsuffix="_ref", how="inner")
    assert len(joined) == len(rec) > 0
    assert (joined["decision"] == joined["decision_ref"]).all()
    assert (joined["predicted_class"] == joined["predicted_class_ref"]).all()
    assert np.nanmax(np.abs(joined["novelty"] - joined["novelty_ref"])) < 1e-4
    assert np.nanmax(np.abs(joined["voi_score"] - joined["voi_score_ref"])) < 1e-4


@needs_demo
def test_undefined_relevance_window_gets_no_voi_decision_and_no_message(runtime):
    out = replay(DEMO, "vibration_only", "CLEAR", None, None)
    undefined = [r for r in out["records"] if r["decision"] == UNDEFINED_RELEVANCE_DECISION]
    assert undefined, "demo windows should include a Misalignment-predicted window"
    assert all(r["action"] == NO_VOI_DECISION_ACTION and r["message_type"] is None for r in undefined)
    assert all(np.isnan(r["voi_score"]) for r in undefined)


@needs_demo
def test_unavailable_link_keeps_every_sendable_message(runtime):
    out = replay(DEMO, "vibration_only", "UNAVAILABLE", None, None)
    sendable = [r for r in out["records"] if r["decision"] in ("SUMMARY", "TRANSMIT")]
    assert sendable
    assert all(r["action"] == "DEFERRED" for r in sendable)  # kept for retry, never delivered or lost


@needs_demo
def test_pending_messages_retry_and_leave_list_when_link_returns():
    rt = EdgeRuntime("vibration_only", channel=UNAVAILABLE)
    data = np.load(DEMO)
    for i in range(len(data["observation_id"])):
        rt.process_window(vibration=data["vibration"][i], observation_id=str(data["observation_id"][i]))
    n_before = len(rt.pending)
    assert n_before > 0
    rt.retry_pending(channel=UNAVAILABLE)
    assert len(rt.pending) == n_before  # link still down: nothing lost, nothing delivered
    from src.communication.fso_channel import CLEAR
    rt.retry_pending(channel=CLEAR)
    assert len(rt.pending) < n_before  # link back: messages reached the channel and left the list


def test_missing_required_modality_raises_instead_of_fabricating():
    rt = EdgeRuntime("vibration_temperature")
    with pytest.raises(ValueError, match="temperature"):
        rt.process_window(vibration=np.zeros((2048, 4), dtype=np.float32))


def test_unknown_config_rejected():
    with pytest.raises(ValueError):
        EdgeRuntime("not_a_config")


def test_first_window_has_zero_temporal_importance_and_reset_clears_state():
    rt = EdgeRuntime("vibration_only")
    x = np.random.default_rng(0).normal(size=(2048, 4)).astype(np.float32)
    assert rt.process_window(vibration=x)["temporal_importance"] == 0.0
    assert rt.process_window(vibration=x * 2)["temporal_importance"] > 0.0
    rt.reset()
    assert rt.process_window(vibration=x)["temporal_importance"] == 0.0
