"""cardio_model.onnx (VGG16, selected by recall) equals the Keras model on every golden WAV; the SVM (RBF) export
(cardio_model_svm_rbf.onnx) equals scikit-learn; /analyze_onnx serves the selected one."""
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("onnxruntime")

from api.routers.onnx import router  # noqa: E402
from audio_engine.features.audio_features import extract_tabular_features  # noqa: E402
from audio_engine.inference.onnx_model import ARTIFACTS, OnnxBestModel  # noqa: E402
from audio_engine.preprocessing.audio import decode_wav  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = sorted((ROOT / "tests/fixtures/golden_v2/wavs").glob("*.wav"))
META = json.loads((ARTIFACTS / "cardio_model.json").read_text(encoding="utf-8"))
SVM_META = json.loads((ARTIFACTS / "cardio_model_svm_rbf.json").read_text(encoding="utf-8"))


def test_selected_model_is_vgg16_by_recall():
    assert META["model_key"] == "vgg16_transfer" and META["input_kind"] == "vgg16_image"
    assert "highest mean test recall" in META["selection"]
    assert META["equivalence_check"]["same_labels"] is True
    assert META["equivalence_check"]["max_abs_diff"] <= META["equivalence_check"]["tolerance_abs"]


def test_vgg16_onnx_matches_keras_on_golden_wavs():
    """Values recorded by the export script (Keras run at export time) vs ONNX Runtime now."""
    model = OnnxBestModel()
    for row in META["equivalence_check"]["per_wav"]:
        got = model.predict((ROOT / "tests/fixtures/golden_v2/wavs" / row["wav"]).read_bytes())
        assert got["score"] == pytest.approx(row["keras"], abs=1e-4), row["wav"]
        assert got["prediction"] == row["label_keras"]


@pytest.mark.parametrize("wav", GOLDEN, ids=lambda p: p.name)
def test_svm_rbf_onnx_matches_sklearn(wav):
    sk = joblib.load(ROOT / SVM_META["source_file"])
    audio = decode_wav(wav.read_bytes())
    expected = float(sk.decision_function(extract_tabular_features(audio.signal, audio.sample_rate).reshape(1, -1))[0])
    got = OnnxBestModel(ARTIFACTS / "cardio_model_svm_rbf.onnx", ARTIFACTS / "cardio_model_svm_rbf.json").predict(audio)
    assert got["score"] == pytest.approx(expected, abs=1e-4)
    assert got["prediction"] == int(expected > 0)


def _client(model=None):
    app = FastAPI()
    app.state.settings = SimpleNamespace(api_max_upload_bytes=20_000_000, min_audio_seconds=0.25, max_audio_seconds=120)
    app.state.onnx_model = model or OnnxBestModel()
    app.include_router(router)
    return TestClient(app)


def test_analyze_onnx_endpoint():
    wav = GOLDEN[1]
    r = _client().post("/analyze_onnx", files={"file": (wav.name, wav.read_bytes(), "audio/wav")})
    assert r.status_code == 200
    body = r.json()
    assert body["model_key"] == "vgg16_transfer" and body["prediction_label"] in {"Normal", "Abnormal"}
    assert 0.0 <= body["score"] <= 1.0 and np.isfinite(body["score"])
    meta = _client().get("/onnx_model").json()
    assert meta["loaded"] and meta["meta"]["model_key"] == "vgg16_transfer"


def test_analyze_onnx_rejects_non_wav_and_reports_missing_model(tmp_path):
    assert _client().post("/analyze_onnx", files={"file": ("x.mp3", b"abc", "audio/mpeg")}).status_code == 415
    missing = OnnxBestModel(onnx_path=tmp_path / "none.onnx", meta_path=tmp_path / "none.json")
    wav = GOLDEN[0]
    r = _client(missing).post("/analyze_onnx", files={"file": (wav.name, wav.read_bytes(), "audio/wav")})
    assert r.status_code == 503 and "ONNX model unavailable" in r.json()["detail"]
