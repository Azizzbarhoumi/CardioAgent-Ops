"""Export SVM (RBF) to ONNX (cardio_model_svm_rbf.onnx) and prove it gives the same outputs as scikit-learn.

Kept as the alternative export. The selected model (`cardio_model.onnx`) is VGG16, highest mean test recall
in benchmark v3: see export_vgg16_onnx.py and docs/mlops/onnx-selection.md.

Best model: SVM (RBF), benchmark v3 (patient-grouped 3-fold CV, mean test):
balanced accuracy 0.812 and ROC AUC 0.895 (both best of the 5), recall 0.839 (2nd, VGG16 0.885 with
specificity 0.676). The whole scikit-learn pipeline (StandardScaler + SVC) is exported, so the ONNX file
takes the same 22 tabular features as the API and returns the SVC decision score (> 0 = abnormal).

    python -m audio_engine.export.export_onnx            # writes cardio_model_svm_rbf.onnx + .json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType

from audio_engine.features.audio_features import extract_tabular_features
from audio_engine.preprocessing.audio import decode_wav

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "audio_engine/artifacts/models/model_manifest.json"
OUT_DIR = ROOT / "audio_engine/artifacts"
GOLDEN = ROOT / "tests/fixtures/golden_v2/wavs"
BEST_KEY = "svm_rbf"
TOLERANCE = 1e-4


def golden_features() -> tuple[list[str], np.ndarray]:
    names, rows = [], []
    for wav in sorted(GOLDEN.glob("*.wav")):
        audio = decode_wav(wav.read_bytes())
        rows.append(extract_tabular_features(audio.signal, audio.sample_rate))
        names.append(wav.name)
    return names, np.vstack(rows)


def cv_test_metrics(api_url: str = "http://localhost:8000") -> dict | None:
    """Mean test metrics of the 3-fold CV, read from the running analysis API (MLflow-backed)."""
    import urllib.request

    try:
        with urllib.request.urlopen(f"{api_url}/benchmark", timeout=30) as r:
            models = json.loads(r.read())["models"]
        test = next(m for m in models if m["model_key"] == BEST_KEY)["mean"]["test"]
        keys = ("recall", "specificity", "balanced_accuracy", "roc_auc", "f1", "accuracy")
        return {k: round(float(test[k]), 4) for k in keys if k in test}
    except Exception:
        return None


def main() -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    info = manifest["models"][BEST_KEY]
    model = joblib.load(ROOT / info["file"])
    n_features = int(model.named_steps["standardscaler"].n_features_in_)

    onx = to_onnx(
        model,
        initial_types=[("features", FloatTensorType([None, n_features]))],
        options={id(model.named_steps["svc"]): {"raw_scores": True, "zipmap": False}},
        target_opset=17,
    )
    onnx_path = OUT_DIR / "cardio_model_svm_rbf.onnx"
    onnx_path.write_bytes(onx.SerializeToString())

    names, x = golden_features()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {"features": x.astype(np.float32)})
    onnx_scores = np.asarray(outputs[1])[:, -1]
    sk_scores = model.decision_function(x)
    diff = float(np.max(np.abs(onnx_scores - sk_scores)))
    same_labels = bool(np.array_equal(onnx_scores > info["threshold"], sk_scores > info["threshold"]))
    if diff > TOLERANCE or not same_labels:
        raise SystemExit(f"ONNX does not match scikit-learn: max |diff| = {diff}, same labels = {same_labels}")

    meta = {
        "model_key": BEST_KEY,
        "display_name": info["display_name"],
        "source_file": info["file"],
        "source_sha256": info["sha256"],
        "onnx_file": "audio_engine/artifacts/cardio_model_svm_rbf.onnx",
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "input_name": "features",
        "input": info["input"],
        "feature_version": info["feature_version"],
        "output": "outputs[1][:, -1] = SVC decision score",
        "score_type": info["score_type"],
        "threshold": info["threshold"],
        "label_rule": info["label_rule"],
        "training_run_id": info.get("training_run_id"),
        "benchmark_parent_run_id": info.get("benchmark_parent_run_id"),
        "cv_test_metrics": cv_test_metrics(),
        "selection": "best balanced accuracy and ROC AUC (mean test, patient-grouped 3-fold CV, benchmark v3)",
        "equivalence_check": {"golden_wavs": names, "max_abs_score_diff": diff, "same_labels": same_labels},
    }
    (OUT_DIR / "cardio_model_svm_rbf.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(onnx_path), "bytes": onnx_path.stat().st_size, **meta["equivalence_check"]}, indent=2))
    return meta


if __name__ == "__main__":
    main()
