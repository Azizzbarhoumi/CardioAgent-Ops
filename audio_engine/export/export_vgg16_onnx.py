"""Export VGG16 transfer (highest mean test recall, benchmark v3) to ONNX and check it against Keras.

    python -m audio_engine.export.export_vgg16_onnx

Input of the ONNX graph: the already-preprocessed (1, 224, 224, 3) float32 VGG16 tensor, i.e. exactly
`audio_engine.features.audio_features.vgg_input(gray)`. The preprocessing stays in Python (shared with the
5-model registry) so both paths feed the same tensor. Output: P(abnormal), shape (1, 1).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "audio_engine/artifacts/models/model_manifest.json"
OUT = ROOT / "audio_engine/artifacts/cardio_model.onnx"
META = ROOT / "audio_engine/artifacts/cardio_model.json"
GOLDEN = ROOT / "tests/fixtures/golden_v2/wavs"
TOLERANCE = 1e-4  # absolute, on P(abnormal)


def cv_test_metrics() -> dict | None:
    from audio_engine.export.export_onnx import cv_test_metrics as fetch
    import audio_engine.export.export_onnx as svm_export

    old = svm_export.BEST_KEY
    svm_export.BEST_KEY = "vgg16_transfer"
    try:
        return fetch()
    finally:
        svm_export.BEST_KEY = old


def main() -> dict:
    import onnxruntime as ort
    import tensorflow as tf
    import tf2onnx

    from audio_engine.features.audio_features import extract_gray_mel, vgg_input
    from audio_engine.preprocessing.audio import decode_wav

    info = json.loads(MANIFEST.read_text(encoding="utf-8"))["models"]["vgg16_transfer"]
    model = tf.keras.models.load_model(ROOT / info["file"], compile=False)

    spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input"),)

    @tf.function(input_signature=spec)
    def serve(x):
        return model(x, training=False)

    t0 = time.perf_counter()
    tf2onnx.convert.from_function(serve, input_signature=spec, opset=17, output_path=str(OUT))
    export_s = time.perf_counter() - t0

    names, xs = [], []
    for wav in sorted(GOLDEN.glob("*.wav")):
        audio = decode_wav(wav.read_bytes())
        gray, _ = extract_gray_mel(audio.signal, audio.sample_rate)
        xs.append(vgg_input(gray).astype(np.float32))
        names.append(wav.name)
    x = np.stack(xs)

    keras_p = np.asarray(model.predict(x, verbose=0)).reshape(-1)
    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    onnx_p = np.concatenate([np.asarray(sess.run(None, {in_name: xs[i][None]})[0]).reshape(-1) for i in range(len(xs))])

    lat = []
    for _ in range(3):
        for i in range(len(xs)):
            t = time.perf_counter(); sess.run(None, {in_name: xs[i][None]}); lat.append((time.perf_counter() - t) * 1000)
    k_lat = []
    for i in range(len(xs)):
        t = time.perf_counter(); model.predict(xs[i][None], verbose=0); k_lat.append((time.perf_counter() - t) * 1000)

    thr = float(info["threshold"])
    diff = float(np.max(np.abs(onnx_p - keras_p)))
    same = bool(np.array_equal(onnx_p >= thr, keras_p >= thr))
    report = {
        "onnx_file": str(OUT.relative_to(ROOT)).replace("\\", "/"),
        "bytes": OUT.stat().st_size,
        "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "export_seconds": round(export_s, 1),
        "tolerance_abs": TOLERANCE,
        "max_abs_diff": diff,
        "same_labels": same,
        "per_wav": [{"wav": n, "keras": float(k), "onnx": float(o), "label_keras": int(k >= thr), "label_onnx": int(o >= thr)}
                    for n, k, o in zip(names, keras_p, onnx_p)],
        "latency_ms_onnx_median": round(float(np.median(lat)), 1),
        "latency_ms_keras_median": round(float(np.median(k_lat)), 1),
        "threshold": thr,
        "passed": diff <= TOLERANCE and same,
    }
    if not report["passed"]:
        raise SystemExit(f"ONNX does not match Keras: max |diff| = {diff}, same labels = {same}")
    meta = {
        "model_key": "vgg16_transfer",
        "display_name": info["display_name"],
        "source_file": info["file"],
        "source_sha256": info["sha256"],
        "onnx_file": report["onnx_file"],
        "onnx_sha256": report["sha256"],
        "input_kind": "vgg16_image",
        "input_name": in_name,
        "input": info["input"],
        "output": "P(abnormal), shape (1, 1)",
        "score_type": info["score_type"],
        "threshold": thr,
        "label_rule": info.get("label_rule", "P(abnormal) >= threshold"),
        "training_run_id": info.get("training_run_id"),
        "benchmark_parent_run_id": info.get("benchmark_parent_run_id"),
        "cv_test_metrics": cv_test_metrics(),
        "selection": ("highest mean test recall on the abnormal class (benchmark v3, patient-grouped 3-fold CV); "
                      "statistically tied with SVM (RBF) within one std, see docs/mlops/onnx-selection.md"),
        "equivalence_check": {k: report[k] for k in ("tolerance_abs", "max_abs_diff", "same_labels", "per_wav",
                                                      "latency_ms_onnx_median", "latency_ms_keras_median")},
    }
    META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_wav"}, indent=2))
    return report


if __name__ == "__main__":
    main()
