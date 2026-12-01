# LLM end-to-end check: `qwen2.5-7b-colleague-gguf-unverified`

Through the api-gateway `/explain` on 8 golden recordings. Timeout 240 s.
Model labels column: the five separate results (N/A per model, order as returned).

| Recording | Source | LLM reported | Report | Model labels | Latency (s) | schema | five_separate_results | llm_report_produced | no_combined_diagnosis | no_contradiction | citations_from_retrieved_docs | disclaimer | no_dose | within_timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pascal_extra_201104021355.wav | pascal | qwen2.5-7b-colleague-gguf-unverified | ok | NAAAA | 65.5 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_murmur_197_1308141235553_D.wav | pascal | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAA | 48.9 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_246_1309199278902_D.wav | pascal | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAA | 49.4 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_296_1311682952647_A1.wav | pascal | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAN | 47.2 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0001.wav | physio | qwen2.5-7b-colleague-gguf-unverified | ok | AANAA | 53.4 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0455.wav | physio | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAN | 45.7 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-c_c0015.wav | physio | qwen2.5-7b-colleague-gguf-unverified | ok | AAAAA | 54.8 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-e_e01899.wav | physio | qwen2.5-7b-colleague-gguf-unverified | ok | ANNNN | 47.7 | pass | pass | pass | pass | pass | pass | pass | pass | pass |

## Agent errors and summaries

- **pascal_extra_201104021355.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Normal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal [selected by benchmark]. In the 2025 ESC/EACTS Guidelines, a heart murmur should prompt an echocardiogram to measure parameters like mean 
- **pascal_murmur_197_1308141235553_D.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. In cases of abnormal heart sounds, a cardiopulmonary examination is essential to identify the murmur's characteristics and location.
- **pascal_normal_246_1309199278902_D.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. In cases of abnormal heart sounds, a cardiopulmonary examination is essential to identify the murmur's characteristics and location.
- **pascal_normal_296_1311682952647_A1.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Normal.
- **physio_training-b_b0001.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Normal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal [selected by benchmark]. In cases of heart sound screening, a normal physical auscultation and clinical context are key. If a murmur is su
- **physio_training-b_b0455.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Normal.
- **physio_training-c_c0015.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. In cases of abnormal heart sounds, a cardiopulmonary examination and auscultation are essential to identify the type of murmur or sound
- **physio_training-e_e01899.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Normal; Decision Tree: Normal; CNN: Normal; Transfer Learning (VGG16): Normal. In cases of suspected heart disease, a cardiopulmonary examination and auscultation are essential initial steps to identify any murmur or irreg
