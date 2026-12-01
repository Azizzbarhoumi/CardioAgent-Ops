# ONNX model selection

**Rule (from the brief):** export the model with the highest recall on the abnormal (pathological) class.

**Source:** MLflow experiment `audio_benchmark`, child fold runs (folds 1, 2, 3) of each parent run, metric
`test_recall`; mean and sample std (ddof = 1) over the 3 folds. Computed on 2026-11-30, not from memory.

## Which benchmark

- **v3 is the benchmark the app serves** (`audio_engine/artifacts/models/model_manifest.json`,
  `benchmark_version: v3`) and the one used for this selection.
- **v2 is superseded**: its PhysioNet labels were inverted (fixed in v3, split manifest
  `Data/processed/splits/v3_labels_fixed`). Its runs stay in MLflow, tagged `benchmark_version = v2`, and are
  not deleted, so the history stays visible.

## Benchmark v3 (labels fixed; the benchmark the app serves)

| Rank | Model | Test recall | Specificity | Balanced accuracy | ROC AUC | Parent run |
|---|---|---|---|---|---|---|
| 1 | **VGG16 transfer** | **0.885 ± 0.037** | 0.676 ± 0.013 | 0.780 ± 0.025 | 0.856 ± 0.021 | `b23e923f` |
| 2 | SVM (RBF) | 0.839 ± 0.055 | 0.784 ± 0.017 | 0.812 ± 0.035 | 0.895 ± 0.023 | `a8f505c1` |
| 3 | SVM (linear) | 0.837 ± 0.048 | 0.664 ± 0.033 | 0.750 ± 0.024 | 0.798 ± 0.012 | `54c05128` |
| 4 | CNN | 0.806 ± 0.085 | 0.767 ± 0.096 | 0.787 ± 0.011 | 0.893 ± 0.023 | `1f324e1f` |
| 5 | Decision tree | 0.752 ± 0.046 | 0.772 ± 0.040 | 0.762 ± 0.010 | 0.821 ± 0.019 | `0802b21a` |

**Statistically tied:** VGG16 and SVM (RBF) differ by 0.045 in mean recall, which is smaller than either model's
std (0.037 and 0.055), so by recall they are tied. SVM (RBF) has the higher balanced accuracy (0.812 vs 0.780)
and ROC AUC (0.895 vs 0.856); VGG16 has the lower specificity (0.676: about 1 in 3 normal recordings flagged).

## Benchmark v2 (superseded, kept for the record)

v2 was computed with **inverted PhysioNet labels**, so its numbers are not used. For the record it ranks:

| Rank | Model | Test recall | Balanced accuracy | ROC AUC |
|---|---|---|---|---|
| 1 | SVM (RBF) | 0.855 ± 0.006 | 0.859 ± 0.013 | 0.924 ± 0.004 |
| 2 | Decision tree | 0.825 ± 0.065 | 0.830 ± 0.003 | 0.877 ± 0.024 |
| 3 | VGG16 transfer | 0.778 ± 0.047 | 0.826 ± 0.004 | 0.895 ± 0.001 |
| 4 | SVM (linear) | 0.766 ± 0.033 | 0.793 ± 0.004 | 0.862 ± 0.006 |
| 5 | CNN | 0.708 ± 0.048 | 0.835 ± 0.009 | 0.911 ± 0.011 |

## Decision

- `audio_engine/artifacts/cardio_model.onnx` = **VGG16 transfer** (v3 recall rule), exported with tf2onnx 1.17,
  opset 17. ONNX Runtime vs Keras on the 8 golden recordings: max |ΔP(abnormal)| = 6.3e-7 (tolerance 1e-4),
  identical labels. Size 63.3 MB. Median latency on this PC: ONNX 52 ms, Keras 183 ms (model call only,
  preprocessing excluded). SHA-256 `f929f955398fcd70a526ff2a233260f23b64137d674b301d365c7f1dde8882f8`.
- `audio_engine/artifacts/cardio_model_svm_rbf.onnx` = SVM (RBF), kept as the alternative (max |Δscore| vs
  scikit-learn 1.3e-6).
- Input of the VGG16 ONNX graph: the preprocessed (1, 224, 224, 3) tensor from
  `audio_engine.features.audio_features.vgg_input`; the preprocessing stays in Python, shared with the app.
- The five app cards are **not** served from ONNX; they still come from the Keras / joblib registry, so the
  golden values do not change. ONNX is used by `/analyze_onnx` and marks which model the benchmark selected.

Reproduce: `python -m audio_engine.export.export_vgg16_onnx` and `python -m audio_engine.export.export_onnx`
(both need the analysis API on :8000 for the CV metrics, and MLflow behind it).

## Which LLM produced the explanation results quoted with this change

The Explain end-to-end run on 2026-11-30 (`frontend/e2e/explain.spec.ts`) used the Ollama model
**`cardio-qwen-7b`**: `qwen2.5:7b-instruct` (Q4_K_M, 7.6B) pulled from the Ollama library on 2026-11-29 and
registered with this project's Modelfile (system prompt only). It is the **base** model: **not fine-tuned**,
and **not** the colleague's GGUF (`llm_finetuning/export/ollama/Qwen2.5-7B-Instruct.Q4_K_M.gguf`), which had not
been imported yet. The e2e test prints the model name returned by `/explain` (`llm_model`). Since 2026-12-01 the
same base model is named `qwen2.5-7b-instruct-base` and labelled "not fine-tuned" (`llm_model_note`); the default
LLM is now the colleague-provided GGUF (see `docs/mlops/llm-model-card.md`).
