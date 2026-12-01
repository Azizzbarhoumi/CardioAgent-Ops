"""Regressions found by the clean-clone check on 2026-12-01."""
from __future__ import annotations

import asyncio
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout


def test_gguf_modelfile_is_not_git_ignored():
    # `*.gguf` also matched docker/llm-server/Modelfile.gguf, so a clone could not build llm-server.
    assert (ROOT / "docker/llm-server/Modelfile.gguf").is_file()
    assert _git("check-ignore", "docker/llm-server/Modelfile.gguf").strip() == ""
    # the model file itself stays ignored
    assert _git("check-ignore", "llm_finetuning/export/ollama/Qwen2.5-7B-Instruct.Q4_K_M.gguf").strip() != ""


def test_split_manifests_are_checked_out_with_lf():
    out = _git("check-attr", "eol", "Data/processed/splits/v3_labels_fixed/fold_1.csv")
    assert out.strip().endswith("eol: lf"), out


def test_run_pipeline_does_not_block_the_event_loop(monkeypatch):
    import agents.graph.cardio_graph as graph

    class SlowGraph:
        def invoke(self, state):
            time.sleep(0.5)
            return {"ok": True}

    monkeypatch.setattr(graph, "compile_cardio_graph", lambda: SlowGraph())

    async def main():
        ticks = 0

        async def ticker():
            nonlocal ticks
            for _ in range(5):
                await asyncio.sleep(0.05)
                ticks += 1

        result, _ = await asyncio.gather(graph.run_pipeline(b"RIFF", "a.wav", "q"), ticker())
        return result, ticks

    result, ticks = asyncio.run(main())
    assert result == {"ok": True}
    assert ticks == 5  # the loop kept running while the graph worked in a thread
    assert threading.main_thread().is_alive()
