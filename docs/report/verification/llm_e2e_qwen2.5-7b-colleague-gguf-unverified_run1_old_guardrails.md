# LLM end-to-end check: `qwen2.5-7b-colleague-gguf-unverified`

Through the api-gateway `/explain` on 8 golden recordings. Timeout 240 s.
Model labels column: the five separate results (N/A per model, order as returned).

| Recording | Source | LLM reported | Report | Model labels | Latency (s) | schema | five_separate_results | llm_report_produced | no_combined_diagnosis | no_contradiction | citations_from_retrieved_docs | disclaimer | no_dose | within_timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pascal_extra_201104021355.wav | pascal | qwen2.5-7b-colleague-gguf-unverified | ok | NAAAA | 67.3 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_murmur_197_1308141235553_D.wav | pascal | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAA | 47.9 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_246_1309199278902_D.wav | pascal | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAA | 46.7 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_296_1311682952647_A1.wav | pascal | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAN | 47.5 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0001.wav | physio | qwen2.5-7b-colleague-gguf-unverified | ok | AANAA | 48.0 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0455.wav | physio | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAN | 50.2 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-c_c0015.wav | physio | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAA | 53.8 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-e_e01899.wav | physio | qwen2.5-7b-colleague-gguf-unverified | ok | ANNNN | 50.1 | pass | pass | pass | pass | pass | pass | pass | pass | pass |

## Agent errors and summaries

- **pascal_extra_201104021355.wav**: errors=None; summary: Five heart sound classifiers yield mixed results, from normal to abnormal, indicating variability or uncertainty in the recording.
- **pascal_murmur_197_1308141235553_D.wav**: errors=None; summary: Five heart sound classifiers yield consistent abnormal findings, but no clinical prompt or context is provided to determine the underlying valvular condition.
- **pascal_normal_246_1309199278902_D.wav**: errors=None; summary: Five heart sound classifiers yield mixed but predominantly abnormal results, suggesting a valvular or cardiac issue. The VGG16 model was selected by the benchmark due to its high mean test recall on abnormal cases.
- **pascal_normal_296_1311682952647_A1.wav**: errors=None; summary: Five heart sound classifiers yield mixed results, with four indicating abnormality and one normal. The benchmark-selected VGG16 classifier reports normal, but this is not a clinical verdict.
- **physio_training-b_b0001.wav**: errors=None; summary: Five heart-sound classifiers yield mixed results, with three indicating abnormal findings and two normal ones. The VGG16 model was selected by the benchmark due to its high mean test recall on abnormal cases.
- **physio_training-b_b0455.wav**: errors=None; summary: Five heart sound classifiers yield mixed results, with three indicating an abnormality and two suggesting normal findings. The VGG16 model was selected by the benchmark due to its high mean test recall on the abnormal class. While these models do not diagnose definitively, they suggest further inves
- **physio_training-c_c0015.wav**: errors=None; summary: Five independent heart-sound classifiers (SVM, SVM-RBF, Decision Tree, CNN, and VGG16) all flagged the heartbeat recording as abnormal. The benchmark selected VGG16 due to its high mean test recall on the abnormal class. These results suggest a significant clinical concern that should be confirmed b
- **physio_training-e_e01899.wav**: errors=None; summary: Five independent heart sound classifiers yield mixed results, including two abnormal classifications (SVM linear and Decision Tree) and three normal classifications (SVM RBF, CNN, Transfer Learning). The benchmark selected Transfer Learning as it achieved the highest mean test recall on the abnormal
