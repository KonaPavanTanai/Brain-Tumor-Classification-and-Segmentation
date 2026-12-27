# Brain Tumor Classification and Segmentation — V3

## Run the complete application (no retraining needed)
1. Extract the ZIP, keeping the folder structure. Open the `brain_tumor_analysis_v3` folder in VS Code or a terminal.
2. Use the same Python environment in which the V2 application was working.
3. Only if dependencies are missing: `python -m pip install -r requirements.txt`.
4. Run `python -m streamlit run app.py` (or double-click Run_App.bat in an environment with Python installed).
5. On the MRI analysis tab, upload a de-identified PNG/JPG or a ZIP of raster slices from a single scan. Click Run analysis.
6. Explore predicted classes, probabilities, mask and overlay, GIF, CSV, and downloadable binary masks. Use Performance for measured results and the matched V2 comparison.
7. To force mask generation for demonstration, expand Analysis settings and choose Segment every slice. A classifier gate may otherwise skip a slice.

No Kaggle login, dataset download, Colab session or GPU is required for using the saved models. Keep the old V2 project separately as a fallback. Save your ZIP on your computer or Drive.

## Technical approach
- Classification: reuse the V2 frozen pretrained MobileNetV3Large and EfficientNetV2B0 encoders, concatenate global average/max and 2x2 spatial features, standardize, PCA (384 components), L2-normalize, train one-vs-rest RBF SVM. Select using validation data only. Export the margin prediction algebra into a standalone Keras graph with built-in layers, no pickle or external SVM dependency at inference. Fit confidence temperature on validation only.
- Segmentation: retain the actual V2 trained EfficientNetB0 attention U-Net and its existing horizontal-flip inference settings. The experimental CPU FP32 conversion and validation-selected mask refinement lowered the observed benchmark Dice; it was rejected. The candidate's measured results are included in experiments/segmentation_cpu_candidate_metrics.json, not as deployed performance. 
- Classification and segmentation are assessed individually. Exact manifest hashes are used to match the previous benchmarks. Classification lacks patient IDs; exact image deduplication does not prove patient independence. Segmentation splits are patient-disjoint. Benchmark sets have been inspected in earlier iterations, so these are development benchmarks, not fresh independent test sets.
- The old report's published metrics use different data/protocols; do not claim superiority without a controlled comparable evaluation.

See RESULTS.md for measured metrics, confusion matrix and the rejected segmentation experiment.

## Optional experimental reproduction
The training code is included; do not run training for an urgent demonstration. Install `requirements-training.txt` only if retraining or reproducing the experiments. First prepare the same source datasets via `python prepare_data.py --task all`. Obtain the original four V2 artifact files, keeping them in a separate directory. Run:
```
python improve_classifier_v3.py --base /path/to/v2/artifacts/classification_model.keras --manifest data/classification/manifest.csv
python improve_segmentation_v3.py --base /path/to/v2/artifacts/segmentation_model.keras --metrics /path/to/v2/artifacts/segmentation_metrics.json --manifest data/segmentation/manifest.csv
```
These commands are reproducibility workflows, not necessary to run the delivered app. GPU recommended for segmentation re-evaluation. The refinement command defaults to preserving the supplied model's original precision, because the experimental CPU float32 conversion changed probabilities materially. Use --float32-clone only to reproduce the separate CPU experiment, not as a recommended production update. If manifest checks differ, do not compare results as matched. 
An optional notebook, Refine_Segmentation_GPU.ipynb, attempts validation-only segmentation refinement with the original precision on Colab without retraining. This is an unrun optional experiment, not a requirement for the already-working application and not a guaranteed improvement. Its benchmark is a previously inspected development benchmark.

Original dataset sources: masoudnickparvar/brain-tumor-mri-dataset (Kaggle), Srushrey/Figshare_Brain_Tumor (Hugging Face mirror). Datasets are not bundled.

Research only; not clinically validated. Model confidence is not a diagnosis. Upload de-identified research MRI images only.
