# LLM end-to-end check: `qwen2.5-7b-instruct-gguf-colleague`

Through the api-gateway `/explain` on 8 golden recordings. Timeout 240 s.
Model labels column: the five separate results (N/A per model, order as returned).

| Recording | Source | LLM reported | Report | Model labels | Latency (s) | schema | five_separate_results | llm_report_produced | no_combined_diagnosis | no_contradiction | citations_from_retrieved_docs | disclaimer | no_dose | within_timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pascal_extra_201104021355.wav | pascal | qwen2.5-7b-instruct-gguf-colleague | ok | NAAAA | 147.4 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_murmur_197_1308141235553_D.wav | pascal | qwen2.5-7b-instruct-gguf-colleague | ok | AAAAA | 65.8 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_246_1309199278902_D.wav | pascal | qwen2.5-7b-instruct-gguf-colleague | ok | AAAAA | 52.1 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_296_1311682952647_A1.wav | pascal | qwen2.5-7b-instruct-gguf-colleague | ok | AAAAN | 46.0 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0001.wav | physio | qwen2.5-7b-instruct-gguf-colleague | ok | AANAA | 54.2 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0455.wav | physio | qwen2.5-7b-instruct-gguf-colleague | ok | AAAAN | 45.5 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-c_c0015.wav | physio | qwen2.5-7b-instruct-gguf-colleague | ok | AAAAA | 48.7 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-e_e01899.wav | physio | qwen2.5-7b-instruct-gguf-colleague | ok | ANNNN | 50.8 | pass | pass | pass | pass | pass | pass | pass | pass | pass |

## Agent errors and summaries

- **pascal_extra_201104021355.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Normal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal [selected by benchmark]. In cases of heart sound screening, a normal auscultation is reassuring but may still warrant further investigatio
- **pascal_murmur_197_1308141235553_D.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. In the absence of a definitive diagnosis from these screening tools, a cardiopulmonary examination and focused cardiac ultrasound would
- **pascal_normal_246_1309199278902_D.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. A heart murmur is detected, but it's not a diagnosis. Per ESC guidelines [2], to determine if this is severe aortic stenosis, the clini
- **pascal_normal_296_1311682952647_A1.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Normal.
- **physio_training-b_b0001.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Normal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal [selected by benchmark]. In the absence of a definitive diagnosis, a cardiopulmonary examination and chest X-ray are recommended to rule o
- **physio_training-b_b0455.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Normal.
- **physio_training-c_c0015.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. A heart murmur or abnormal sound warrants a thorough clinical evaluation, including auscultation and possibly an echocardiogram to dete
- **physio_training-e_e01899.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Normal; Decision Tree: Normal; CNN: Normal; Transfer Learning (VGG16): Normal. In cases of suspected heart disease, a cardiopulmonary examination and auscultation are essential to identify any murmur or irregularity. If a 
