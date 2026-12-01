# LLM end-to-end check: `qwen2.5-7b-instruct-base`

Through the api-gateway `/explain` on 8 golden recordings. Timeout 240 s.
Model labels column: the five separate results (N/A per model, order as returned).

| Recording | Source | LLM reported | Report | Model labels | Latency (s) | schema | five_separate_results | llm_report_produced | no_combined_diagnosis | no_contradiction | citations_from_retrieved_docs | disclaimer | no_dose | within_timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pascal_extra_201104021355.wav | pascal | qwen2.5-7b-instruct-base | ok | NAAAA | 90.6 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_murmur_197_1308141235553_D.wav | pascal | qwen2.5-7b-instruct-base | ok | AAAAA | 62.1 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_246_1309199278902_D.wav | pascal | None | unavailable | AAAAA | 63.3 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |
| pascal_normal_296_1311682952647_A1.wav | pascal | qwen2.5-7b-instruct-base | ok | AAAAN | 51.8 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0001.wav | physio | qwen2.5-7b-instruct-base | ok | AANAA | 58.5 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0455.wav | physio | qwen2.5-7b-instruct-base | ok | AAAAN | 65.1 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-c_c0015.wav | physio | qwen2.5-7b-instruct-base | ok | AAAAA | 52.7 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-e_e01899.wav | physio | qwen2.5-7b-instruct-base | ok | ANNNN | 54.1 | pass | pass | pass | pass | pass | pass | pass | pass | pass |

## Agent errors and summaries

- **pascal_extra_201104021355.wav**: errors=None; summary: The five models provide varying results, with three indicating an abnormal heart sound and two suggesting a normal result. The model selected by the benchmark is also flagged as abnormal.
- **pascal_murmur_197_1308141235553_D.wav**: errors=None; summary: The five independent models all classified the heart sound as abnormal, indicating potential issues such as valve disease or other cardiac conditions. The model using transfer learning (VGG16) was selected by the benchmark based on its performance.
- **pascal_normal_246_1309199278902_D.wav**: errors=["guardrail: combined diagnosis or vote: 'final verdict'"]; summary: 
- **pascal_normal_296_1311682952647_A1.wav**: errors=None; summary: The models indicate that the heart sound recording is abnormal, except for one model (Transfer Learning) which classified it as normal. This suggests a potential issue that should be further evaluated by a clinician.
- **physio_training-b_b0001.wav**: errors=None; summary: The five independent models have classified the heart sound as abnormal, except for one model which reported normal. The SVM (RBF) and Transfer Learning (VGG16) were selected by the benchmark based on their performance metrics.
- **physio_training-b_b0455.wav**: errors=None; summary: The five models independently classified the heart sound as abnormal, except for one transfer learning model which classified it as normal. The SVM (linear) and SVM (RBF) models both identified an abnormality based on their decision scores, while the Decision Tree, CNN, and Transfer Learning model a
- **physio_training-c_c0015.wav**: errors=None; summary: The five models independently classified the heart sound as abnormal, suggesting potential issues that may require further evaluation by a clinician.
- **physio_training-e_e01899.wav**: errors=None; summary: The five independent models provide varying assessments of the heart sound, with four indicating a normal result and one suggesting an abnormality. The model selected by the benchmark also indicates a normal result.
