"""The ONNX best model (cardio_model.onnx) equals the scikit-learn SVM (RBF) on every golden WAV,
and /analyze_onnx serves it."""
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


def test_meta_describes_the_selected_best_model():
    assert META["model_key"] == "svm_rbf"
    assert META["threshold"] == 0.0 and META["label_rule"] == "decision_score > 0"
    assert META["equivalence_check"]["same_labels"] is True


@pytest.mark.parametrize("wav", GOLDEN, ids=lambda p: p.name)
def test_onnx_matches_sklearn_on_golden_wavs(wav):
    sk = joblib.load(ROOT / META["source_file"])
    audio = decode_wav(wav.read_bytes())
    expected = float(sk.decision_function(extract_tabular_features(audio.signal, audio.sample_rate).reshape(1, -1))[0])
    got = OnnxBestModel().predict(audio)
    assert got["score"] == pytest.approx(expected, abs=1e-4)
    assert got["prediction"] == int(expected > 0)
    assert got["runtime"] == "onnxruntime"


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
    assert body["model_name"] == "SVM (RBF)" and body["prediction_label"] in {"Normal", "Abnormal"}
    assert np.isfinite(body["score"]) and body["cv_test_metrics"]["balanced_accuracy"] > 0.5


def test_analyze_onnx_rejects_non_wav_and_reports_missing_model(tmp_path):
    assert _client().post("/analyze_onnx", files={"file": ("x.mp3", b"abc", "audio/mpeg")}).status_code == 415
    missing = OnnxBestModel(onnx_path=tmp_path / "none.onnx", meta_path=tmp_path / "none.json")
    wav = GOLDEN[0]
    r = _client(missing).post("/analyze_onnx", files={"file": (wav.name, wav.read_bytes(), "audio/wav")})
    assert r.status_code == 503 and "ONNX model unavailable" in r.json()["detail"]
