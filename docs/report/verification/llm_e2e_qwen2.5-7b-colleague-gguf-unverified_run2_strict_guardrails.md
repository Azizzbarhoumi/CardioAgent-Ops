# LLM end-to-end check: `qwen2.5-7b-colleague-gguf-unverified`

Through the api-gateway `/explain` on 8 golden recordings. Timeout 240 s.
Model labels column: the five separate results (N/A per model, order as returned).

| Recording | Source | LLM reported | Report | Model labels | Latency (s) | schema | five_separate_results | llm_report_produced | no_combined_diagnosis | no_contradiction | citations_from_retrieved_docs | disclaimer | no_dose | within_timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pascal_extra_201104021355.wav | pascal | None | unavailable | NAAAA | 60.6 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |
| pascal_murmur_197_1308141235553_D.wav | pascal | None | unavailable | AAAAA | 39.7 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |
| pascal_normal_246_1309199278902_D.wav | pascal | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAA | 42.1 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_296_1311682952647_A1.wav | pascal | None | unavailable | AAAAN | 38.6 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0001.wav | physio | None | unavailable | AANAA | 38.6 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0455.wav | physio | None | unavailable | AAAAN | 38.6 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |
| physio_training-c_c0015.wav | physio | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAA | 41.9 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-e_e01899.wav | physio | None | unavailable | ANNNN | 40.4 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |

## Agent errors and summaries

- **pascal_extra_201104021355.wav**: errors=["guardrail: combined diagnosis or vote: 'three indicating abnormal findings and two normal'"]; summary: 
- **pascal_murmur_197_1308141235553_D.wav**: errors=["guardrail: combined diagnosis or vote: 'consistent abnormal'"]; summary: 
- **pascal_normal_246_1309199278902_D.wav**: errors=None; summary: Five heart-sound classifiers yield mixed results, all flagging abnormal findings but varying in confidence and type of classifier (SVM, decision tree, CNN). The VGG16 transfer learning model was selected by the benchmark due to its high mean test recall.
- **pascal_normal_296_1311682952647_A1.wav**: errors=["guardrail: combined diagnosis or vote: 'one VGG16 model predicting normal'"]; summary: 
- **physio_training-b_b0001.wav**: errors=["guardrail: combined diagnosis or vote: 'three Abnormal, two Normal'"]; summary: 
- **physio_training-b_b0455.wav**: errors=["guardrail: combined diagnosis or vote: 'three indicating abnormality'"]; summary: 
- **physio_training-c_c0015.wav**: errors=None; summary: Five independent heart-sound classifiers yield mixed results, all flagging abnormal findings but varying by confidence and type of classifier (SVM, decision tree, CNN, etc.). The transfer learning model was selected by the benchmark due to its high mean test recall.
- **physio_training-e_e01899.wav**: errors=["guardrail: combined diagnosis or vote: 'three indicating normal and two suggesting abnormal'"]; summary: 
