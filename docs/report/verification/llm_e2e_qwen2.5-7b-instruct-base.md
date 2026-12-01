# LLM end-to-end check: `qwen2.5-7b-instruct-base`

Through the api-gateway `/explain` on 8 golden recordings. Timeout 240 s.
Model labels column: the five separate results (N/A per model, order as returned).

| Recording | Source | LLM reported | Report | Model labels | Latency (s) | schema | five_separate_results | llm_report_produced | no_combined_diagnosis | no_contradiction | citations_from_retrieved_docs | disclaimer | no_dose | within_timeout |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pascal_extra_201104021355.wav | pascal | qwen2.5-7b-instruct-base | ok | NAAAA | 73.3 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_murmur_197_1308141235553_D.wav | pascal | qwen2.5-7b-instruct-base | ok | AAAAA | 50.7 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_246_1309199278902_D.wav | pascal | qwen2.5-7b-instruct-base | ok | AAAAA | 54.3 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| pascal_normal_296_1311682952647_A1.wav | pascal | qwen2.5-7b-instruct-base | ok | AAAAN | 54.0 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0001.wav | physio | qwen2.5-7b-instruct-base | ok | AANAA | 54.7 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-b_b0455.wav | physio | qwen2.5-7b-instruct-base | ok | AAAAN | 54.5 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-c_c0015.wav | physio | qwen2.5-7b-instruct-base | ok | AAAAA | 56.4 | pass | pass | pass | pass | pass | pass | pass | pass | pass |
| physio_training-e_e01899.wav | physio | qwen2.5-7b-instruct-base | ok | ANNNN | 51.0 | pass | pass | pass | pass | pass | pass | pass | pass | pass |

## Agent errors and summaries

- **pascal_extra_201104021355.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Normal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. A clinician should perform a thorough auscultation and echocardiography to confirm or rule out any heart murmurs, as the models have indi
- **pascal_murmur_197_1308141235553_D.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. A clinician should consider performing an echocardiogram to confirm or rule out any heart murmur, as it provides robust measures and co
- **pascal_normal_246_1309199278902_D.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. A clinician should consider performing an echocardiogram to confirm or rule out any heart murmur, as it can provide robust measures and
- **pascal_normal_296_1311682952647_A1.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Normal. A clinician should perform a thorough auscultation and possibly an echocardiogram to confirm or rule out any heart murmur, as the models 
- **physio_training-b_b0001.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Normal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. A clinician should perform auscultation and possibly echocardiography to confirm or rule out a heart murmur, as the guidelines recommend 
- **physio_training-b_b0455.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Normal. A clinician should perform a thorough auscultation and, if necessary, an echocardiogram to confirm or rule out any heart murmur, as the g
- **physio_training-c_c0015.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Abnormal; Decision Tree: Abnormal; CNN: Abnormal; Transfer Learning (VGG16): Abnormal. A clinician should consider auscultation and echocardiography to confirm or rule out a heart murmur, as the ESC guidelines recommend th
- **physio_training-e_e01899.wav**: errors=None; summary: Each model reads the recording on its own: SVM (linear): Abnormal; SVM (RBF): Normal; Decision Tree: Normal; CNN: Normal; Transfer Learning (VGG16): Normal.
