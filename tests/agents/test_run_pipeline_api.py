"""/run_pipeline returns the best model, the 5 models and a text RAG context, whatever shape the graph state has."""
from fastapi.testclient import TestClient

import agents.orchestrator.server as server

STATE = {
    "audio_prediction_label": "Normal", "audio_confidence": 0.65, "audio_model_name": "SVM (RBF) (ONNX)",
    "audio_analysis": {"duration_s": 18.4, "sample_rate_after_resampling": 2000},
    "best_model": {"model_name": "SVM (RBF)", "runtime": "onnxruntime", "score": -0.6, "threshold": 0.0, "prediction": 0, "prediction_label": "Normal"},
    "all_models": [{"model_name": "CNN", "prediction_label": "Normal"}],
    # KnowledgeRAGAgent's dict form (when audio_result is present in the state)
    "rag_context": {"query": "q", "retrieved_chunks": [{"source": "ESC 2025.pdf", "score": 0.65, "content": "TTE is recommended"}]},
    "rag_sources": [{"text": "TTE is recommended", "source": "ESC 2025.pdf", "score": 0.65}],
    "clinical_summary": "Normal heart sounds on the best model.", "llm_reasoning": "Normal heart sounds on the best model.", "recommendations": ["Routine follow-up"],
    "confidence_assessment": "medium", "errors": [],
}


def test_run_pipeline_output(monkeypatch):
    async def fake(wav, filename, prompt):
        return STATE

    monkeypatch.setattr(server, "run_pipeline", fake)
    r = TestClient(server.app).post("/run_pipeline", files={"file": ("a.wav", b"RIFF", "audio/wav")}, data={"user_prompt": "q"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["best_model"]["runtime"] == "onnxruntime" and len(body["all_models"]) == 1
    assert "TTE is recommended" in body["rag_output"]["context"] and "ESC 2025.pdf" in body["rag_output"]["context"]
    assert body["audio_result"]["model_name"] == "SVM (RBF) (ONNX)"
