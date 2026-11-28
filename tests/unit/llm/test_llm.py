"""Unit tests for LLM dataset preparation, QLoRA config, GGUF export, Colab notebook, and Ollama Modelfile."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.schemas.models import ClinicalReasoningReport
from llm_finetuning.configs.qlora_config import ExportConfig, QLoRAConfig
from llm_finetuning.dataset.prepare_dataset import (
    DEFAULT_OUTPUT_FILE,
    build_instruction_sample,
    generate_dataset,
    generate_pcg_schema_examples,
    is_cardiology_text,
    load_hf_cardiology_corpus,
)
from llm_finetuning.export.export_gguf import export_to_gguf, render_modelfile
from llm_finetuning.training.finetune_qlora import format_chat_text, run_qlora_training


def test_qlora_config_defaults_and_validation():
    cfg = QLoRAConfig()
    assert cfg.base_model == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg.load_in_4bit is True
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32
    assert "q_proj" in cfg.target_modules

    with pytest.raises(ValidationError):
        QLoRAConfig(lora_r=1)

    with pytest.raises(ValidationError):
        QLoRAConfig(target_modules=[])


def test_cardiology_keyword_filtering():
    assert is_cardiology_text("Patient with aortic stenosis and systolic murmur.")
    assert is_cardiology_text("Echocardiography shows mitral regurgitation.")
    assert not is_cardiology_text("Dermatology rash on left forearm.")


def test_pcg_schema_examples_are_bilingual_binary_and_strictly_valid():
    examples = generate_pcg_schema_examples(total_count=100)
    assert len(examples) == 100
    en_examples = [e for e in examples if e["language"] == "en"]
    fr_examples = [e for e in examples if e["language"] == "fr"]
    assert len(en_examples) == 50
    assert len(fr_examples) == 50

    for item in examples:
        # Binary ONNX input format (does not require suspected_timing)
        assert "PCG prediction:" in item["input"]
        assert "confidence:" in item["input"]
        assert "suspected_timing" not in item["input"]
        assert "json" in item["instruction"].lower()
        # Output must strictly validate against ClinicalReasoningReport
        report = ClinicalReasoningReport.model_validate_json(item["output"])
        assert report.grounded is True
        assert report.risk_level in {"low", "moderate", "high"}
        assert len(report.recommended_next_steps) >= 1


def test_build_instruction_sample_formats_chatml_messages():
    pcg_item = generate_pcg_schema_examples(total_count=2)[0]
    sample = build_instruction_sample(pcg_item)
    assert len(sample.messages) == 3
    assert [m.role for m in sample.messages] == ["system", "user", "assistant"]
    chat_text = format_chat_text(sample.model_dump())
    assert "<|im_start|>system" in chat_text
    assert "<|im_end|>" in chat_text


def test_offline_corpus_fallback_and_dataset_generation(tmp_path: Path):
    fallback_rows = load_hf_cardiology_corpus(
        target_count=10,
        cache_path=tmp_path / "missing_cache.jsonl",
        allow_network=False,
    )
    assert len(fallback_rows) >= 5

    out_file = tmp_path / "cardio_instructions.jsonl"
    samples = generate_dataset(
        output_path=out_file,
        corpus_dir=tmp_path,
        target_corpus_count=10,
        pcg_count=20,
        allow_network=False,
    )
    assert out_file.is_file()
    lines = [line for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == len(samples) >= 25
    first = json.loads(lines[0])
    assert {"id", "instruction", "input", "output", "messages"}.issubset(first.keys())


def test_processed_cardio_instructions_jsonl_has_hf_and_100_pcg_examples():
    assert DEFAULT_OUTPUT_FILE.is_file()
    records = [json.loads(line) for line in DEFAULT_OUTPUT_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    qa_records = [r for r in records if r["category"] == "cardiology_qa"]
    pcg_records = [r for r in records if r["category"] == "pcg_clinical_reasoning_json"]
    assert 250 <= len(qa_records) <= 300
    assert len(pcg_records) == 100
    for rec in pcg_records:
        ClinicalReasoningReport.model_validate_json(rec["output"])


def test_finetune_qlora_dry_run(tmp_path: Path):
    dataset_path = tmp_path / "cardio_instructions.jsonl"
    generate_dataset(
        output_path=dataset_path,
        corpus_dir=tmp_path,
        target_corpus_count=5,
        pcg_count=10,
        allow_network=False,
    )
    cfg = QLoRAConfig(dataset_path=dataset_path, output_dir=tmp_path / "out")
    result = run_qlora_training(cfg, dry_run=True)
    assert result["status"] == "dry_run_ok"
    assert result["base_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert result["num_samples"] >= 15


def test_colab_notebook_and_gguf_export_dry_run(tmp_path: Path):
    nb_path = Path(__file__).resolve().parents[3] / "llm_finetuning" / "notebooks" / "finetune_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    nb_src = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "unsloth/Qwen2.5-7B-Instruct-bnb-4bit" in nb_src
    assert "q4_k_m" in nb_src
    assert "mlflow" in nb_src.lower()

    cfg = ExportConfig(adapter_dir=tmp_path / "adapter", gguf_output_dir=tmp_path / "gguf")
    result = export_to_gguf(cfg, dry_run=True)
    assert result["status"] == "dry_run_ok"
    assert result["quantization_method"] == "q4_k_m"

    modelfile_path = Path(__file__).resolve().parents[3] / "llm_finetuning" / "export" / "ollama" / "Modelfile"
    assert modelfile_path.is_file()
    content = modelfile_path.read_text(encoding="utf-8")
    assert "FROM ./Qwen2.5-7B-Instruct.Q4_K_M.gguf" in content
    assert "TEMPLATE " in content
    assert "SYSTEM " in content
    assert "PARAMETER temperature 0.1" in content
    assert "FROM " in render_modelfile()
