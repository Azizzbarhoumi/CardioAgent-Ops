"""POST /analyze_onnx: the selected best model (SVM RBF) through ONNX Runtime."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from audio_engine.preprocessing.audio import decode_wav

router = APIRouter()


@router.get("/onnx_model")
def onnx_model(request: Request) -> dict:
    model = request.app.state.onnx_model
    ok = model.load()
    return {"loaded": ok, "error": model.error, "meta": model.meta if ok else None}


@router.post("/analyze_onnx")
async def analyze_onnx(request: Request, file: UploadFile = File(...)) -> dict:
    filename = file.filename or "recording.wav"
    if not filename.lower().endswith(".wav"):
        raise HTTPException(status_code=415, detail="Upload a .wav audio file.")
    settings = request.app.state.settings
    wav_bytes = await file.read(settings.api_max_upload_bytes + 1)
    if len(wav_bytes) > settings.api_max_upload_bytes:
        raise HTTPException(status_code=413, detail="The uploaded file exceeds the configured size limit.")
    try:
        audio = decode_wav(wav_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not settings.min_audio_seconds <= audio.duration_s <= settings.max_audio_seconds:
        raise HTTPException(status_code=422, detail=f"Recording length {audio.duration_s:.2f} s is outside the accepted range.")
    try:
        result = request.app.state.onnx_model.predict(audio)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"filename": filename, **result}
