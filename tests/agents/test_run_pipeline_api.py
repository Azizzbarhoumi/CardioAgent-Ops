"""/run_pipeline returns the five separate results, the report state and a text RAG context."""
from fastapi.testclient import TestClient

import agents.orchestrator.server as server

STATE = {
    "audio_result": {"status": "ok", "simulated": False, "duration_s": 18.4, "selected_model_key": "svm_rbf", "models": [
        {"model_key": "svm_rbf", "model_name": "SVM (RBF)", "prediction_label": "Normal", "score": -0.6, "threshold": 0.0,
         "selected_by_benchmark": True},
        {"model_key": "cnn_custom", "model_name": "CNN", "prediction_label": "Abnormal", "score": 0.4, "threshold": 0.29}]},
    # KnowledgeRAGAgent's dict form (when audio_result is present in the state)
    "rag_context": {"query": "q", "retrieved_chunks": [{"source": "ESC 2025.pdf", "score": 0.65, "content": "TTE is recommended"}]},
    "rag_sources": [{"text": "TTE is recommended", "source": "ESC 2025.pdf", "score": 0.65}],
    "reasoning_report": {"report_status": "ok", "llm_used": True, "summary": "SVM (RBF) reports Normal; CNN reports Abnormal.",
                         "recommended_next_steps": ["Confirm with a clinician."], "guideline_references": ["[1] ESC 2025.pdf"],
                         "disclaimer": "Educational use only, not a diagnosis."},
    "errors": [],
}


def test_run_pipeline_output(monkeypatch):
    async def fake(wav, filename, prompt):
        return STATE

    monkeypatch.setattr(server, "run_pipeline", fake)
    r = TestClient(server.app).post("/run_pipeline", files={"file": ("a.wav", b"RIFF", "audio/wav")}, data={"user_prompt": "q"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert [m["prediction_label"] for m in body["audio_result"]["models"]] == ["Normal", "Abnormal"]
    assert body["audio_result"]["models"][0]["selected_by_benchmark"] is True
    assert body["clinical_reasoning"]["report_status"] == "ok" and body["simulated"] is False and body["banner"] is None
    assert "TTE is recommended" in body["rag_output"]["context"]
    assert "best_model" not in body and "all_models" not in body
