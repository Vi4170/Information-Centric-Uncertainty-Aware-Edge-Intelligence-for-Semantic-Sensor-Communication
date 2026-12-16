"""Single-window edge runtime (deployment preparation for the Raspberry Pi).

Takes ONE raw sensor window at a time and returns the full traceable result:

    raw window -> normalise -> encoders -> fusion head -> prediction
    -> novelty / uncertainty / relevance / temporal importance / cost
    -> canonical VoI engine -> decision -> message -> (simulated) FSO channel

Nothing here is a new model or a new formula. Every step calls the same
modules the offline experiments use (Tasks 31-49); the only new code is the
single-window glue and the state that has to persist between windows:

  * the previous fused representation (temporal importance compares each
    window with the one before it; the first window scores 0.0, as in batch)
  * the pending list: messages that were BUFFERed, or DEFERRED because the
    simulated link was down. They are kept and can be retried. By default this
    list is in memory and lost with the process; pass a MessageQueue (Task 52)
    to keep it on disk, with acknowledgement tracking and automatic retries.

Differences from the offline batch path, all disclosed:
  * Novelty reference comes from the persisted per-config centroid and
    distance bounds in multimodal_novelty_config.json, so no training data
    is needed on the device.
  * Relevance-undefined windows (predicted Misalignment/Unbalance) get the
    same UNDEFINED_RELEVANCE outcome as Task 39: no VoI score, no message.
  * The FSO channel is still the Task 44 SIMULATION. With real hardware the
    `transmit` step is the only piece that would be replaced.

Run a replay:  python -m src.edge.runtime --windows data/edge_demo/windows.npz
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List, Optional

import keras
import numpy as np

from src.cnn.model import EMBEDDING_LAYER_NAME
from src.communication.channel_aware import CommunicationAction, attempt_buffered, evaluate_communication_action
from src.communication.fso_channel import PRESETS, ChannelCondition, ChannelParameters, DeliveryOutcome
from src.communication.message import CommunicationMessage, MessageType, build_message
from src.communication.message_queue import EnqueueStatus, MessageQueue, QueuedMessage, message_id
from src.ims_pipeline.preprocessing import apply_normalization
from src.multimodal_pipeline import fusion as fu
from src.multimodal_pipeline import preprocessing as pp
from src.multimodal_pipeline import representation as rep
from src.multimodal_pipeline.novelty import NOVELTY_CONFIG_JSON_PATH, NOVELTY_REFERENCE_CLASS
from src.multimodal_pipeline.uncertainty_relevance import (
    EXPECTED_FAULT_TYPE_LABELS,
    NUM_CLASSES,
    compute_relevance_batch,
)
from src.multimodal_pipeline.voi_integration import UNDEFINED_RELEVANCE_DECISION, nominal_communication_cost
from src.novelty.novelty import DistanceNoveltyDetector
from src.temporal.temporal import compute_temporal_importance
from src.uncertainty.uncertainty import compute_predictive_entropy
from src.voi.voi_engine import VoIEngine

DATASET_NAME = "multimodal_kaist"
NO_VOI_DECISION_ACTION = "NO_VOI_DECISION"


def _feature_extractor(model: keras.Model, layer_name: str) -> keras.Model:
    return keras.Model(inputs=model.input, outputs=model.get_layer(layer_name).output)


class EdgeRuntime:
    """Loads everything once; `process_window` is then called per window."""

    _last_condition: Optional[ChannelCondition] = None  # of the link, at the last service_queue() call

    def __init__(
        self,
        fusion_config: str = "vibration_only",
        channel: ChannelParameters = PRESETS[ChannelCondition.CLEAR],
        base_seed: int = 42,
        max_pending: int = 10_000,
        queue: Optional[MessageQueue] = None,
    ) -> None:
        if fusion_config not in fu.FUSION_CONFIGS:
            raise ValueError(f"Unknown fusion config '{fusion_config}'. Expected one of {tuple(fu.FUSION_CONFIGS)}")
        self.fusion_config = fusion_config
        self.modalities = fu.FUSION_CONFIGS[fusion_config]
        self.channel = channel
        self.base_seed = base_seed
        self.max_pending = max_pending
        # With a queue, self.pending only holds messages the disk refused; they move to the queue later.
        self.queue = queue

        self.normalization = pp.load_normalization_params()
        self.encoders: Dict[str, keras.Model] = {}
        if "vibration" in self.modalities:
            self.encoders["vibration"] = _feature_extractor(
                rep.load_encoder(rep.VIBRATION_MODEL_PATH), EMBEDDING_LAYER_NAME
            )
        if "motor_current" in self.modalities:
            self.encoders["motor_current"] = _feature_extractor(
                rep.load_encoder(rep.MOTOR_CURRENT_MODEL_PATH), EMBEDDING_LAYER_NAME
            )

        head = fu.load_fusion_head(fusion_config)
        # One forward pass returns both the fused representation and the class probabilities.
        self.head = keras.Model(
            inputs=head.input, outputs=[head.get_layer("fused_representation").output, head.output]
        )

        self.detector = self._load_novelty_reference(fusion_config)
        self.engine = VoIEngine()
        self.resource_cost = nominal_communication_cost()

        self.n_processed = 0
        self._prev_fused: Optional[np.ndarray] = None
        self.pending: List[CommunicationMessage] = []
        self.pending_dropped_for_capacity = 0

    @staticmethod
    def _load_novelty_reference(fusion_config: str) -> DistanceNoveltyDetector:
        with open(NOVELTY_CONFIG_JSON_PATH, "r", encoding="utf-8") as handle:
            info = json.load(handle)["configurations"][fusion_config]
        detector = DistanceNoveltyDetector(reference_class=NOVELTY_REFERENCE_CLASS, embedding_dim=fu.FUSED_DIM)
        detector.reference_centroid = np.asarray(info["reference_centroid"], dtype=np.float32)
        detector.d_min = float(info["training_distance_bounds"]["d_min"])
        detector.d_max = float(info["training_distance_bounds"]["d_max"])
        detector.is_fitted = True
        return detector

    def reset(self) -> None:
        """Forget the previous window (call at a new recording / condition boundary)."""
        self._prev_fused = None

    # ------------------------------------------------------------------
    def _modality_representations(
        self,
        vibration: Optional[np.ndarray],
        current: Optional[np.ndarray],
        temperature_mean: Optional[np.ndarray],
    ) -> np.ndarray:
        parts = []
        for modality in fu.MODALITY_ORDER:
            if modality not in self.modalities:
                continue
            if modality == "vibration":
                if vibration is None:
                    raise ValueError("configuration needs a vibration window, none given")
                x = apply_normalization(np.asarray(vibration)[None], **self._norm("vibration"))
                parts.append(np.asarray(self.encoders["vibration"](x, training=False), dtype=np.float32))
            elif modality == "motor_current":
                if current is None:
                    raise ValueError("configuration needs a motor-current window, none given")
                x = apply_normalization(np.asarray(current)[None], **self._norm("motor_current"))
                parts.append(np.asarray(self.encoders["motor_current"](x, training=False), dtype=np.float32))
            else:
                if temperature_mean is None:
                    raise ValueError("configuration needs temperature means, none given")
                x = apply_normalization(np.asarray(temperature_mean, dtype=np.float32)[None], **self._norm("temperature"))
                parts.append(x.astype(np.float32))
        return np.concatenate(parts, axis=1)

    def _norm(self, modality: str) -> Dict[str, float]:
        params = self.normalization[modality]
        return {"mean": params["mean"], "std": params["std"]}

    # ------------------------------------------------------------------
    def process_window(
        self,
        vibration: Optional[np.ndarray] = None,
        current: Optional[np.ndarray] = None,
        temperature_mean: Optional[np.ndarray] = None,
        observation_id: Optional[str] = None,
        sequence_index: Optional[int] = None,
    ) -> Dict[str, object]:
        """Score one raw window.

        Args:
            vibration: raw samples, shape (2048, 4), channel order as in Task 32.
            current: raw motor-current samples, shape (n, 3).
            temperature_mean: per-window mean of the two housing thermocouples, shape (2,), raw units.
            observation_id: stable id for traceability (generated if omitted).
            sequence_index: order information carried into the message.
        """
        t0 = time.perf_counter()
        index = self.n_processed
        if not observation_id:
            # The index restarts at 0 with the process; with a durable queue the id must not repeat.
            run = f"r{self.queue.run_id}_" if self.queue is not None else ""
            observation_id = f"{self.fusion_config}_live_{run}{index:08d}"

        concat = self._modality_representations(vibration, current, temperature_mean)
        fused, probabilities = self.head(concat, training=False)
        fused = np.asarray(fused, dtype=np.float32)
        probabilities = np.asarray(probabilities, dtype=np.float32)

        predicted = int(np.argmax(probabilities, axis=1)[0])
        novelty = float(self.detector.score(fused)[0])
        uncertainty = float(compute_predictive_entropy(probabilities, num_classes=NUM_CLASSES)[0])
        relevance = float(compute_relevance_batch(probabilities)[0])
        if self._prev_fused is None:
            temporal = 0.0
        else:
            temporal = float(compute_temporal_importance(np.vstack([self._prev_fused, fused]))[1])
        self._prev_fused = fused

        record: Dict[str, object] = {
            "observation_id": observation_id,
            "fusion_config": self.fusion_config,
            "predicted_class": predicted,
            "predicted_fault_type": EXPECTED_FAULT_TYPE_LABELS[predicted],
            "novelty": novelty,
            "uncertainty": uncertainty,
            "task_relevance": relevance,
            "temporal_importance": temporal,
            "resource_cost": self.resource_cost,
            "channel_condition": self.channel.condition.value,
        }

        if np.isnan(relevance):
            record.update(
                voi_score=float("nan"),
                decision=UNDEFINED_RELEVANCE_DECISION,
                message_type=None,
                action=NO_VOI_DECISION_ACTION,
                channel_outcome=None,
                payload_size_bytes=0,
            )
        else:
            result = self.engine.compute(novelty, uncertainty, relevance, temporal, self.resource_cost)
            message = build_message(
                result,
                observation_id=observation_id,
                dataset=DATASET_NAME,
                experiment_id=self.fusion_config,
                predicted_condition=EXPECTED_FAULT_TYPE_LABELS[predicted],
                sequence_index=sequence_index,
            )
            if self.queue is None:
                outcome = evaluate_communication_action(message, self.channel, seed=self.base_seed + index)
                if outcome.action in (CommunicationAction.BUFFERED.value, CommunicationAction.DEFERRED.value):
                    self._keep_pending(message)
                communication = {"action": outcome.action, "channel_outcome": outcome.channel_outcome}
            else:
                communication = self._communicate_durably(message, seed=self.base_seed + index)
            record.update(
                voi_score=result.voi_score,
                decision=result.decision.value,
                message_type=message.message_type,
                **communication,
                payload_size_bytes=message.payload_size_bytes,
            )

        self.n_processed += 1
        record["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return record

    # ------------------------------------------------------------------
    def _keep_pending(self, message: CommunicationMessage) -> None:
        if len(self.pending) >= self.max_pending:
            # Never silent: the overflow is counted and reported in summary().
            self.pending.pop(0)
            self.pending_dropped_for_capacity += 1
        self.pending.append(message)

    def _communicate_durably(self, message: CommunicationMessage, seed: int) -> Dict[str, object]:
        """Store first, then send, so a crash at any point leaves the message on disk."""
        if message.message_type == MessageType.NONE.value:
            return {"action": CommunicationAction.NOT_SENT.value, "channel_outcome": None, "queue_status": None}
        status = self.queue.enqueue(message)
        if status is EnqueueStatus.STORAGE_ERROR:
            # Keep working without the disk: send now, and hold in memory whatever is not acknowledged.
            outcome = evaluate_communication_action(message, self.channel, seed=seed)
            if (outcome.channel_outcome or {}).get("outcome") != DeliveryOutcome.DELIVERED.value:
                self._keep_pending(message)
            action, channel_outcome = outcome.action, outcome.channel_outcome
        elif status in (EnqueueStatus.DUPLICATE, EnqueueStatus.REJECTED_FULL):
            action, channel_outcome = CommunicationAction.NOT_SENT.value, None
        elif message.message_type == MessageType.BUFFERED.value:
            action, channel_outcome = CommunicationAction.BUFFERED.value, None
        else:
            sent: List = []

            def send(item: QueuedMessage) -> str:
                sent.append(evaluate_communication_action(item.message, self.channel, seed=seed))
                return sent[-1].channel_outcome["outcome"]

            self.queue.deliver(send, only=message_id(message))
            # Nothing sent: the disk failed right after storing. The message is safe and is sent later.
            action = sent[0].action if sent else CommunicationAction.DEFERRED.value
            channel_outcome = sent[0].channel_outcome if sent else None
        return {"action": action, "channel_outcome": channel_outcome, "queue_status": status.value}

    def service_queue(self, channel: Optional[ChannelParameters] = None, limit: Optional[int] = 20) -> List[Dict[str, object]]:
        """Automatic retries: send unacknowledged SUMMARY/TRANSMIT messages whose backoff has passed.
        Call it regularly. BUFFER messages stay held until `retry_pending` releases them, unless the queue
        has a BufferPolicy: then the highest VoI goes first everywhere, BUFFER messages expire, and on a
        CLEAR link they are sent one by one at the policy's rate. limit=0 sends nothing."""
        channel = channel or self.channel
        if self.queue is None or self.queue.buffer is None:
            return self._send_queued(channel, self.base_seed, limit=limit)
        previous, self._last_condition = self._last_condition, channel.condition
        if previous not in (None, channel.condition) and channel.condition is not ChannelCondition.UNAVAILABLE:
            self.queue.link_restored()
        results = self._send_queued(channel, self.base_seed, limit=limit, by_voi=True)
        if limit != 0:
            results += self._send_queued(channel, self.base_seed, buffered=True)
        return results

    def _send_queued(self, channel: ChannelParameters, seed: int, buffered: bool = False, **options) -> List[Dict[str, object]]:
        if self.queue is None:
            raise RuntimeError("this runtime has no durable queue")
        while self.pending and self.queue.enqueue(self.pending[0]) is not EnqueueStatus.STORAGE_ERROR:
            self.pending.pop(0)  # the disk works again
        results: List[Dict[str, object]] = []

        def send(item: QueuedMessage) -> str:
            held = item.message.message_type == MessageType.BUFFERED.value
            attempt = attempt_buffered if held else evaluate_communication_action
            # A new seed for every try: with a fixed one the simulated channel would repeat the same loss forever.
            outcome = attempt(item.message, channel, seed=seed + 7919 * item.seq + item.attempts + item.deferrals)
            results.append(outcome.to_dict())
            return outcome.channel_outcome["outcome"]

        if buffered:
            self.queue.service_buffer(send if channel.condition is ChannelCondition.CLEAR else None)
        else:
            self.queue.deliver(send, **options)
        return results

    def retry_pending(self, channel: Optional[ChannelParameters] = None, seed: Optional[int] = None) -> List[Dict[str, object]]:
        """Re-attempt every kept message (BUFFERED or DEFERRED) once. Messages
        that reach the channel leave the list; the rest stay. With a durable
        queue this also releases BUFFER messages and ignores the backoff, and a
        message leaves only when acknowledged or out of attempts."""
        channel = channel or self.channel
        if self.queue is not None:
            seed = seed if seed is not None else self.base_seed
            return self._send_queued(channel, seed, release_held=True, ignore_backoff=True)
        results, still_pending = [], []
        for i, message in enumerate(self.pending):
            seed_i = (seed if seed is not None else self.base_seed) + i
            if message.message_type == "BUFFERED":
                outcome = attempt_buffered(message, channel, seed=seed_i)
            else:
                outcome = evaluate_communication_action(message, channel, seed=seed_i)
            results.append(outcome.to_dict())
            if outcome.action == CommunicationAction.DEFERRED.value:
                still_pending.append(message)
        self.pending = still_pending
        return results

    def summary(self) -> Dict[str, object]:
        summary: Dict[str, object] = {
            "fusion_config": self.fusion_config,
            "windows_processed": self.n_processed,
            "pending_messages": len(self.pending),
            "pending_dropped_for_capacity": self.pending_dropped_for_capacity,
        }
        if self.queue is not None:
            summary["queue"] = self.queue.stats()
        return summary


# ----------------------------------------------------------------------
# Replay of saved windows (functional check on the device; not an evaluation)
# ----------------------------------------------------------------------


def replay(
    npz_path: str,
    fusion_config: str,
    channel_name: str,
    out_path: Optional[str],
    limit: Optional[int],
    queue: Optional[MessageQueue] = None,
) -> Dict[str, object]:
    data = np.load(npz_path, allow_pickle=False)
    runtime = EdgeRuntime(fusion_config, channel=PRESETS[ChannelCondition(channel_name)], queue=queue)
    n = len(data["observation_id"]) if limit is None else min(limit, len(data["observation_id"]))
    needs_current = "motor_current" in runtime.modalities
    needs_temp = "temperature" in runtime.modalities

    records, skipped = [], 0
    prev_condition = None
    for i in range(n):
        condition = str(data["condition_code"][i])
        if condition != prev_condition:
            runtime.reset()  # a new recording starts: no previous window to compare with
            prev_condition = condition
        if (needs_current and not bool(data["has_current"][i])) or (needs_temp and not bool(data["has_temperature"][i])):
            skipped += 1
            continue
        records.append(
            runtime.process_window(
                vibration=data["vibration"][i],
                current=data["current"][i] if needs_current else None,
                temperature_mean=data["temperature_mean"][i] if needs_temp else None,
                observation_id=str(data["observation_id"][i]),
                sequence_index=int(data["window_index"][i]),
            )
        )
        if queue is not None:
            runtime.service_queue()

    if out_path:
        with open(out_path, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, default=str) + "\n")

    latencies = np.array([r["latency_ms"] for r in records]) if records else np.array([0.0])
    decisions: Dict[str, int] = {}
    for r in records:
        decisions[r["decision"]] = decisions.get(r["decision"], 0) + 1
    summary = {
        **runtime.summary(),
        "windows_skipped_missing_modality": skipped,
        "decision_counts": decisions,
        "latency_ms": {
            "mean": float(latencies.mean()),
            "median": float(np.median(latencies)),
            "p95": float(np.percentile(latencies, 95)),
            "max": float(latencies.max()),
        },
    }
    return {"summary": summary, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay saved raw windows through the edge runtime.")
    parser.add_argument("--windows", required=True, help="npz file made by src.edge.make_demo_windows")
    parser.add_argument("--config", default="vibration_only", choices=list(fu.FUSION_CONFIGS))
    parser.add_argument("--channel", default="CLEAR", choices=[c.value for c in ChannelCondition])
    parser.add_argument("--out", default=None, help="write one JSON line per window here")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--queue-db", default=None, help="keep undelivered messages in this SQLite file across restarts")
    args = parser.parse_args()
    message_queue = MessageQueue(args.queue_db) if args.queue_db else None
    result = replay(args.windows, args.config, args.channel, args.out, args.limit, message_queue)
    if message_queue is not None:
        message_queue.close()
    print(json.dumps(result["summary"], indent=2))
