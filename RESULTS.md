# V3 measured results

The model selection used the validation partition, not labels from the benchmark. The benchmark has already been inspected in earlier iterations and is therefore a development benchmark, not a fresh independent test set.

## Main comparison (same manifest for each task)

| Metric | V2 | V3 | Change |
|---|---:|---:|---:|
| Classification accuracy | 89.55% | 89.61% | +0.06 pp |
| Balanced accuracy | 89.43% | 89.50% | +0.07 pp |
| Macro F1 | 0.8939 | 0.8941 | +0.0001 |
| Classification log loss (lower is better) | 0.4386 | 0.4147 | -0.0239 |
| Segmentation mean Dice | 0.7464 | 0.7464 | +0.0000 |
| Segmentation mean IoU | 0.6546 | 0.6546 | +0.0000 |
| Segmentation patient-macro Dice | 0.7389 | 0.7389 | +0.0000 |

Classification correct predictions: 1414 → 1415 out of 1579; this is a small net gain.
Selected V3 validation accuracy: 98.11% on 901 images. This is **not** the benchmark accuracy.
Segmentation benchmark: 542 slices from 45 patients. Validation Dice: 0.7605.
Refinement: hflip; threshold 0.5; postprocessing none.

## Classification per class

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| glioma | 0.9483 | 0.8146 | 0.8764 | 383 |
| meningioma | 0.9147 | 0.7854 | 0.8451 | 396 |
| pituitary | 0.9292 | 0.9850 | 0.9563 | 400 |
| notumor | 0.8189 | 0.9950 | 0.8984 | 400 |

## Confusion matrix (rows actual; columns predicted)

| Actual / Predicted | glioma | meningioma | pituitary | notumor |
|---|---:|---:|---:|---:|
| glioma | 312 | 23 | 7 | 41 |
| meningioma | 15 | 311 | 23 | 47 |
| pituitary | 1 | 5 | 394 | 0 |
| notumor | 1 | 1 | 0 | 398 |

## Segmentation Dice per category

| Category | V2 | V3 |
|---|---:|---:|
| meningioma | 0.8165 | 0.8165 |
| glioma | 0.6170 | 0.6170 |
| pituitary | 0.8752 | 0.8752 |

## Limitations
- Classification has no patient IDs; exact deduplication does not establish patient independence or eliminate near duplicates.
- Segmentation split is patient-disjoint, and selection optimizes validation patient-macro Dice. The two tasks are evaluated separately and datasets may overlap.
- The seniors' project report uses different data/evaluation protocols. These results do not establish that V3 outperforms it.
- Research prototype only; not for diagnosis or treatment.

## Rejected CPU precision/refinement experiment

We tested 4 flip configurations, multiple probability thresholds and connected component policies using the validation patients. The validation-selected option for the FP32 clone was vertical-flip averaging, threshold 0.60, largest-connected-component mask. On the previously inspected 542-slice benchmark it produced Dice **0.6898**, IoU **0.5976** and patient-macro Dice **0.6757**. The FP32 baseline alone had Dice 0.6961. A separate 8-slice spot-check found substantial differences between original-precision and FP32-clone predictions. The uploaded V2 segmenter therefore remains deployed unchanged; we do not claim a segmentation improvement. The numerical candidate experiment is archived for transparency, not deployed.

The original precision model is retained byte-for-byte. The V3 classifier exported into a standard Keras graph matched the reference SVM logits on the export check, with maximum absolute error 0.0000742. Both models loaded in an end-to-end real dataset slice smoke test. Seven offline core tests passed, and the Streamlit app's two tabs rendered without errors.
