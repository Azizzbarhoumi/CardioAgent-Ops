"""The best model (SVM RBF) served through ONNX Runtime: `audio_engine/artifacts/cardio_model.onnx`.

Built by `python -m audio_engine.export.export_onnx`, which also writes `cardio_model.json` with the
threshold, label rule, provenance and the equivalence check against the scikit-learn original.
It uses the same decoder and the same 22 tabular features as the 5-model registry.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from audio_engine.features.audio_features import extract_tabular_features
from audio_engine.preprocessing.audio import AudioInput, decode_wav

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
LABELS = {0: "Normal", 1: "Abnormal"}


class OnnxBestModel:
    def __init__(self, onnx_path: Path | None = None, meta_path: Path | None = None):
        self.onnx_path = Path(onnx_path or os.getenv("ONNX_MODEL_PATH", ARTIFACTS / "cardio_model.onnx"))
        self.meta_path = Path(meta_path or os.getenv("ONNX_META_PATH", ARTIFACTS / "cardio_model.json"))
        self._session = None
        self.meta: dict = {}
        self.error: str | None = None

    def load(self) -> bool:
        if self._session is not None:
            return True
        try:
            import onnxruntime as ort

            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self._session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
            self.error = None
            return True
        except Exception as exc:  # missing file, missing runtime, corrupt model
            self.error = f"ONNX model unavailable ({self.onnx_path.name}): {exc}"
            return False

    @property
    def loaded(self) -> bool:
        return self._session is not None

    def predict(self, wav: bytes | AudioInput) -> dict:
        if not self.load():
            raise RuntimeError(self.error)
        audio = wav if isinstance(wav, AudioInput) else decode_wav(wav)
        start = time.perf_counter()
        features = extract_tabular_features(audio.signal, audio.sample_rate).reshape(1, -1).astype(np.float32)
        outputs = self._session.run(None, {self.meta.get("input_name", "features"): features})
        score = float(np.asarray(outputs[1]).reshape(1, -1)[0, -1])
        threshold = float(self.meta.get("threshold", 0.0))
        prediction = int(score > threshold)
        return {
            "model_key": self.meta.get("model_key"),
            "model_name": self.meta.get("display_name"),
            "runtime": "onnxruntime",
            "onnx_sha256": self.meta.get("onnx_sha256"),
            "score": score,
            "score_type": self.meta.get("score_type"),
            "threshold": threshold,
            "label_rule": self.meta.get("label_rule"),
            "prediction": prediction,
            "prediction_label": LABELS[prediction],
            "distance_to_threshold": abs(score - threshold),
            "latency_ms": (time.perf_counter() - start) * 1000.0,
            "duration_s": float(audio.duration_s),
            "selection": self.meta.get("selection"),
            "cv_test_metrics": self.meta.get("cv_test_metrics"),
            "training_run_id": self.meta.get("training_run_id"),
        }
