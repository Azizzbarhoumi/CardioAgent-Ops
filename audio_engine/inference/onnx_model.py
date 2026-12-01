"""The benchmark-selected model served through ONNX Runtime: `audio_engine/artifacts/cardio_model.onnx`.

Selected model: VGG16 transfer (highest mean test recall on the abnormal class, benchmark v3), exported by
`python -m audio_engine.export.export_vgg16_onnx`. `cardio_model.json` holds the threshold, label rule,
provenance and the ONNX-vs-Keras equivalence check. The SVM (RBF) export is kept as
`cardio_model_svm_rbf.onnx` (tabular input), and this class serves either one, driven by `input_kind`.

The five app cards are NOT served from this file: they come from the model registry (Keras / joblib).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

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

    def _inputs(self, audio: AudioInput) -> np.ndarray:
        if self.meta.get("input_kind") == "vgg16_image":
            from audio_engine.features.audio_features import extract_gray_mel, vgg_input

            gray, _ = extract_gray_mel(audio.signal, audio.sample_rate)
            return vgg_input(gray).astype(np.float32)[None]
        from audio_engine.features.audio_features import extract_tabular_features

        return extract_tabular_features(audio.signal, audio.sample_rate).reshape(1, -1).astype(np.float32)

    def predict(self, wav: bytes | AudioInput) -> dict:
        if not self.load():
            raise RuntimeError(self.error)
        audio = wav if isinstance(wav, AudioInput) else decode_wav(wav)
        start = time.perf_counter()
        x = self._inputs(audio)
        outputs = self._session.run(None, {self.meta.get("input_name", "features"): x})
        threshold = float(self.meta.get("threshold", 0.0))
        if self.meta.get("input_kind") == "vgg16_image":
            score = float(np.asarray(outputs[0]).reshape(-1)[0])
            prediction = int(score >= threshold)
        else:  # SVM pipeline: outputs[1][:, -1] = decision score
            score = float(np.asarray(outputs[1]).reshape(1, -1)[0, -1])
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
            "latency_ms": (time.perf_counter() - start) * 1000.0,
            "duration_s": float(audio.duration_s),
            "selection": self.meta.get("selection"),
            "cv_test_metrics": self.meta.get("cv_test_metrics"),
            "training_run_id": self.meta.get("training_run_id"),
        }
