# Breast Cancer Classification from Thermal Images

A deep-learning project that explores **benign vs. malignant classification** using breast thermography images from the DMR-IR thermography dataset. The primary baseline is **MobileNetV2** with transfer learning. The notebook also contains experiments with ResNet50 and EfficientNet-B0, a weighted-voting ensemble, and model-interpretability visualizations using Grad-CAM.

> **Important medical disclaimer:** This is an educational and experimental machine-learning project. It is not a medical device, has not been established as clinically valid, and must not be used to diagnose, screen for, or make treatment decisions about breast cancer. Grad-CAM highlights model activation regions; these are not confirmed cancer cells or clinically validated lesion locations.

## Contents

- [Project overview](#project-overview)
- [Models and methods](#models-and-methods)
- [Dataset](#dataset)
- [Training pipeline](#training-pipeline)
- [Evaluation and visualizations](#evaluation-and-visualizations)
- [Requirements](#requirements)
- [Run the notebook](#run-the-notebook)
- [Outputs](#outputs)
- [Reproducibility and limitations](#reproducibility-and-limitations)

## Project overview

The notebook builds an image-classification pipeline for two classes:

| Dataset folder | Label used by the notebook |
|---|---|
| `negative` | `0` — Benign |
| `positive` | `1` — Malignant |

The primary workflow uses a pretrained MobileNetV2 backbone and replaces its final classification layer with a two-class output layer. The model is fine-tuned on the thermography images and evaluated on training, validation, and test splits.

The notebook is designed to run in **Google Colab** and includes GPU detection, dataset ZIP upload and extraction, model training, evaluation, visualization, and artifact saving.

## Models and methods

### Primary baseline: MobileNetV2

- Loads MobileNetV2 with the default pretrained Torchvision weights.
- Replaces the final classifier layer for the two target classes.
- Uses cross-entropy loss and the AdamW optimizer.
- Uses a `ReduceLROnPlateau` learning-rate scheduler.
- Selects and restores the model weights associated with the best validation accuracy.

### Additional model experiments

The notebook also contains comparison and ensemble experiments involving:

- ResNet50
- EfficientNet-B0
- A weighted-voting ensemble of model predictions

Additional model-comparison code defines other Torchvision backbones and attention-enhanced variants. These are experimental notebook sections; they should not be interpreted as evidence that every defined architecture was successfully trained or evaluated in a single run.

### Class imbalance handling

A `WeightedRandomSampler` is used for the training data. It assigns higher sampling weights to examples from the less represented class and samples with replacement. This changes the composition of sampled training batches; it does not modify the original dataset.

### Image preprocessing and augmentation

Images are resized to **224 × 224** pixels and normalized using the ImageNet channel means and standard deviations.

Training augmentation includes:

- Random horizontal flipping
- Small random rotations
- Small shifts and scale changes
- Random brightness and contrast adjustments

Validation and test images are resized and normalized without the random training augmentations.

## Dataset

The notebook expects a ZIP archive of the DMR-IR thermography dataset. In Google Colab, it prompts you to upload the archive and extracts it under `/content`.

The code searches the extracted directory for a folder containing the three split directories:

```text
dataset-root/
├── train/
│   ├── negative/
│   │   └── <case-folder>/
│   │       └── grey_images/
│   │           ├── image_1.jpg
│   │           └── ...
│   └── positive/
│       └── <case-folder>/
│           └── grey_images/
│               ├── image_1.jpg
│               └── ...
├── validation/
│   ├── negative/
│   └── positive/
└── test/
    ├── negative/
    └── positive/
```

The custom dataset class searches within each class for case folders containing a `grey_images` directory and reads supported image files from there.

**Dataset access:** Obtain the dataset from its authorized source and follow its licensing, access, and usage conditions. The dataset itself is not included in this repository/notebook file.

## Training pipeline

The main MobileNetV2 configuration in the notebook is:

| Parameter | Value |
|---|---:|
| Input image size | 224 × 224 |
| Batch size | 32 |
| Maximum epochs | 100 |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Optimizer | AdamW |
| Loss | CrossEntropyLoss |
| Learning-rate scheduler | ReduceLROnPlateau |
| Random seed | 42 |
| Number of classes | 2 |
| Data-loader workers | 2 |

The notebook seeds Python, NumPy, and PyTorch and configures cuDNN for deterministic behavior. Exact reproducibility can still depend on the software, hardware, and operations used.

## Evaluation and visualizations

The notebook calculates classification metrics including:

- **Accuracy** — fraction of predictions that are correct.
- **Precision** — fraction of predicted malignant cases that are malignant in the labels.
- **Recall** — fraction of malignant-labelled cases that the model identifies.
- **F1-score** — harmonic mean of precision and recall.
- **ROC-AUC** — area under the receiver operating characteristic curve.

It also generates or displays:

- Confusion matrices
- ROC curves for training, validation, and test splits
- Accuracy, loss, and F1-score curves
- Model-comparison bar and radar charts
- Predicted malignant-probability plots
- Probability-calibration curves
- Grad-CAM heatmaps and overlays
- Example predictions grouped into true positives, true negatives, false positives, and false negatives

### Understanding Grad-CAM

Grad-CAM uses gradients flowing into a convolutional layer to produce a coarse heatmap of image regions that contributed to a model's class score. In this project, it is used to inspect model attention on thermal images.

These maps explain aspects of the model's computation; they do **not** identify cancer tissue, prove that a prediction is correct, or provide a clinical localization.

## Requirements

The notebook was developed for Google Colab. Its main Python dependencies include:

- Python
- PyTorch
- Torchvision
- NumPy
- pandas
- Matplotlib
- Seaborn
- Pillow
- Albumentations
- OpenCV (`cv2`)
- scikit-learn

The notebook installs Albumentations in its first setup cell. Google Colab also provides the `google.colab` upload and download utilities used by the notebook.

For a local environment, install the Python packages with:

```bash
pip install torch torchvision numpy pandas matplotlib seaborn pillow \
    albumentations opencv-python scikit-learn
```

Use a PyTorch build appropriate for your CUDA setup if you plan to train with an NVIDIA GPU. The notebook automatically selects CUDA when available and otherwise uses the CPU.

## Run the notebook

1. Open `Copy_of_breast_cancer_mobilenetv2_colab.ipynb` in Google Colab.
2. Select a GPU runtime if one is available: **Runtime → Change runtime type → T4 GPU** (or another available accelerator).
3. Run the setup and import cells.
4. When prompted, upload the DMR-IR dataset ZIP archive.
5. Confirm that the extracted dataset contains `train`, `validation`, and `test` directories with the expected class/case/`grey_images` structure.
6. Execute the notebook cells in order.
7. Review the training logs, evaluation metrics, and generated plots.
8. Download the saved artifacts using the notebook's download cell if required.

The main dataset path is initially set to:

```python
DATASET_ROOT = "/content/dmr-ir thermography dataset"
```

If your extracted folder has a different name or location, update this variable before running the dataset setup cell.

## Outputs

The notebook writes its main artifacts to:

```text
/content/outputs/
```

The primary MobileNetV2 workflow defines the following output files:

| File | Description |
|---|---|
| `best_mobilenetv2.pth` | Best-validation MobileNetV2 checkpoint (as defined by the notebook) |
| `mobilenetv2_training_history.csv` | Per-epoch training history |
| `mobilenetv2_roc_curves.png` | ROC curves |
| `mobilenetv2_confusion_matrix.png` | Test confusion matrix |
| `mobilenetv2_gradcam.png` | Grad-CAM visualization |
| `mobilenetv2_final_best_model.pth` | Final checkpoint with model weights and selected evaluation metadata |

Other notebook sections save additional comparison charts, confusion-matrix tables, attention overlays, and evaluation summaries in the same output directory.

## Reproducibility and limitations

- The notebook uses a fixed random seed (`42`) and deterministic cuDNN settings, but bit-for-bit reproducibility is not guaranteed across all environments.
- The dataset must be obtained separately; results depend on the exact dataset version, split, and preprocessing.
- The notebook contains multiple experimental sections. Run cells in order and verify that the required model variables and outputs exist before running later comparison cells.
- One notebook section explicitly warns that its diagnostic demonstration uses an in-sample test dataset consisting of **eight embedded thermal page images**. Results from that demonstration are for functional pipeline/visual verification only and are not statistically generalizable benchmarks.
- Do not treat high scores on a small or non-independent test set as evidence of clinical performance. Reliable medical-imaging evaluation requires appropriate patient-level separation, sufficiently large independent cohorts, external validation, and clinical review.

## Project file

```text
.
└── Copy_of_breast_cancer_mobilenetv2_colab.ipynb
```

---

**Disclaimer:** This repository is intended for learning and research experimentation in computer vision and deep learning. It is not intended for clinical use.
