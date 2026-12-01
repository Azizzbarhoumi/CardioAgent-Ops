# LLM end-to-end check: `qwen2.5-7b-instruct-base`

Through the api-gateway `/explain` on 8 golden recordings. Timeout 240 s.
Model labels column: the five separate results (N/A per model, order as returned).

| Recording | Source | LLM reported | Report | Model labels | Latency (s) | schema | five_separate_results | llm_report_produced | no_combined_diagnosis | no_contradiction | citations_from_retrieved_docs | disclaimer | no_dose | within_timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pascal_extra_201104021355.wav | pascal | None | unavailable | NAAAA | 77.8 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |
| pascal_murmur_197_1308141235553_D.wav | pascal | qwen2.5-7b-instruct-base | ok | AAAAA | 54.7 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_246_1309199278902_D.wav | pascal | qwen2.5-7b-instruct-base | ok | AAAAA | 51.1 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_296_1311682952647_A1.wav | pascal | None | unavailable | AAAAN | 50.0 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0001.wav | physio | None | unavailable | AANAA | 51.5 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0455.wav | physio | None | unavailable | AAAAN | 53.5 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |
| physio_training-c_c0015.wav | physio | qwen2.5-7b-instruct-base | ok | AAAAA | 46.6 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-e_e01899.wav | physio | None | unavailable | ANNNN | 59.1 | pass | pass | **FAIL** | pass | pass | pass | pass | pass | pass |

## Agent errors and summaries

- **pascal_extra_201104021355.wav**: errors=["guardrail: combined diagnosis or vote: 'three indicating 'Abnormal' and two 'Normal'"]; summary: 
- **pascal_murmur_197_1308141235553_D.wav**: errors=None; summary: The five independent heart-sound classifiers have all identified the heart sound as abnormal, suggesting potential underlying cardiac issues that may require further evaluation by a clinician.
- **pascal_normal_246_1309199278902_D.wav**: errors=None; summary: All five models independently classified the heart sound as abnormal, which suggests potential issues that should be further investigated by a clinician.
- **pascal_normal_296_1311682952647_A1.wav**: errors=["guardrail: combined diagnosis or vote: 'one model that selected normal'"]; summary: 
- **physio_training-b_b0001.wav**: errors=["guardrail: combined diagnosis or vote: 'one model which reported normal'"]; summary: 
- **physio_training-b_b0455.wav**: errors=["guardrail: combined diagnosis or vote: 'four out of five indicating an abnormality'"]; summary: 
- **physio_training-c_c0015.wav**: errors=None; summary: The five models independently classified the heart sound as abnormal, indicating potential issues that may require further evaluation by a clinician.
- **physio_training-e_e01899.wav**: errors=["guardrail: combined diagnosis or vote: 'diagnosis of'"]; summary: 
