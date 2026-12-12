# Flood Image Classification from Social Media Photos

**A Comparative Study of Deep Transfer Learning Models on the European Flood 2013 Dataset**

Neural Network Lab Project, Department of CSE, International Islamic University Chittagong (IIUC)

| Member | Student ID |
|---|---|
| Masudur Rahman | C231130 |
| A A R Farabi | C231127 |

Course teacher: Monir Ahmad, Lecturer, CSE, IIUC

---

## Overview

Photos shared by people during a flood can show where water has reached, but there are far too many to check by hand. This project trains image classifiers that decide whether a photo shows visible flooding.

- **Task:** binary image classification, *Flooded* vs. *Not Flooded*
- **Approach:** five ImageNet-pretrained CNNs fine-tuned under identical settings, with the best model chosen by Macro F1
- **Best model:** EfficientNetB0, with **92.28% accuracy**, **0.865 Macro F1** and **0.963 AUC** on the held-out test set

![Sample images](results/sample_images.png)

## Dataset

**European Flood 2013** (Barz et al., 2018)

- 3,710 ground-level photos, mostly from the Central European floods of May/June 2013 (Wikimedia Commons)
- Labels from hydrologists. This project uses the *Flooding* label: an image is relevant if it helps determine whether an area is flooded.
- Images: https://archive.org/download/european-flood-2013/european-flood-2013_imgs_small.zip (1.1 GB, smaller side 512 px)
- Labels: https://github.com/cvjena/eu-flood-dataset (`relevance/flooding.txt`)

| Split | Total | Flooded | Not Flooded |
|---|---|---|---|
| Train | 2,647 | 2,247 | 400 |
| Validation | 532 | 453 | 79 |
| Test | 531 | 451 | 80 |

The split is stratified and **duplicate-aware**: near-identical photos (cosine similarity > 0.98 on 16×16 grayscale fingerprints) are grouped and always placed in the same split, so the test set does not contain copies of training images.

## Method

1. Resize images to 224×224 and cache them.
2. Group near-duplicates, then split 70/15/15 with `StratifiedGroupKFold`.
3. Augment training images (horizontal flip, rotation, zoom, contrast) and apply balanced class weights.
4. For each backbone (ResNet50, EfficientNetB0, DenseNet121, MobileNetV2, ConvNeXtTiny):
   - Head: Global Average Pooling → Dropout 0.3 → Dense 256 (ReLU) → Dropout 0.3 → Dense 1 (sigmoid)
   - **Phase 1:** frozen backbone, train head (Adam, lr 1e-3, up to 15 epochs)
   - **Phase 2:** unfreeze top 30% of the backbone, BatchNorm kept frozen (Adam, lr 1e-5, up to 15 epochs)
   - Early stopping on validation loss (patience 5), best weights restored
5. Evaluate on the test set and select the best model by Macro F1.

## Results

| Model | Params (M) | Accuracy | Precision (F) | Recall (F) | F1 (F) | Macro F1 | AUC |
|---|---|---|---|---|---|---|---|
| ResNet50 | 24.11 | 90.58% | 96.74% | 92.02% | 94.32% | 0.834 | 0.954 |
| **EfficientNetB0** | **4.38** | **92.28%** | 97.90% | 92.90% | **95.34%** | **0.865** | 0.963 |
| DenseNet121 | 7.30 | 89.45% | 97.36% | 90.02% | 93.55% | 0.823 | 0.944 |
| MobileNetV2 | 2.59 | 88.51% | 93.33% | **93.13%** | 93.23% | 0.777 | 0.936 |
| ConvNeXtTiny | 28.02 | 91.34% | **98.33%** | 91.35% | 94.71% | 0.854 | **0.968** |
| *Majority baseline* | – | *84.93%* | – | – | – | *0.459* | *0.500* |

(F) = Flooded class. Predicting "Flooded" for every image already gives 84.93% accuracy, so Macro F1 is used to select the model.

![Model comparison](results/model_comparison.png)

**EfficientNetB0 (best model):**

| Training curves | Confusion matrix |
|---|---|
| ![Curves](results/curves/EfficientNetB0_curves.png) | ![Confusion matrix](results/confusion_matrix/EfficientNetB0_cm.png) |

Curves, confusion matrices and misclassified examples for every model are in [`results/`](results/).

## Comparison with the Base-Paper Method

The base paper (Barz et al., 2020) classifies flood images with frozen ImageNet ResNet-50 features and a linear SVM. We re-implemented that method on **the same split and test set** (`Baseline_ResNet50_SVM_EuropeanFlood.ipynb`) so the numbers are directly comparable.

| Model | Method | Accuracy | Macro F1 | F1 (Flooded) | Recall (Not Flooded) | AUC | AP |
|---|---|---|---|---|---|---|---|
| Majority class | Trivial baseline | 84.93% | 0.459 | 0.919 | 0.000 | 0.500 | 0.849 |
| ResNet-50 + Linear SVM | Base paper method | 88.70% | 0.809 | 0.931 | 0.825 | 0.936 | 0.988 |
| ResNet50 | Ours (fine-tuned) | 90.58% | 0.834 | 0.943 | 0.825 | 0.955 | 0.992 |
| **EfficientNetB0** | **Ours (fine-tuned)** | **92.28%** | **0.865** | **0.953** | 0.888 | 0.964 | 0.993 |
| DenseNet121 | Ours (fine-tuned) | 89.45% | 0.823 | 0.936 | 0.863 | 0.944 | 0.989 |
| MobileNetV2 | Ours (fine-tuned) | 88.51% | 0.777 | 0.932 | 0.625 | 0.936 | 0.988 |
| ConvNeXtTiny | Ours (fine-tuned) | 91.34% | 0.854 | 0.947 | **0.913** | **0.968** | **0.994** |

EfficientNetB0 improves on the base-paper method by **+3.58** points accuracy, **+5.54** points Macro F1, **+2.74** points AUC and **+0.52** points AP.

## How to Run (Google Colab)

1. Put `european-flood-2013_imgs_small.zip` in a Google Drive folder. The label zip from GitHub is optional; the notebook downloads it if it is missing.
2. Open `Flood_Classification_EuropeanFlood2013.ipynb` in Colab and select **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all**. The notebook finds the dataset folder in Drive automatically.

Resized images are cached and results are saved to `MyDrive/NN_EUFlood_Project/`. Models that have already finished are skipped when the notebook is run again. A full run takes about 1.5 hours on a T4 GPU.

Local setup: `pip install -r requirements.txt`. The Drive-mount cell is Colab-specific.

## Repository Structure

```
.
├── Flood_Classification_EuropeanFlood2013.ipynb   # final proposed method
├── Baseline_ResNet50_SVM_EuropeanFlood.ipynb      # base-paper method on the same split
├── requirements.txt
├── results/                                        # tables, curves, confusion matrices, errors
└── experiments/                                    # earlier attempts (kept as required)
    └── floodnet/                                   # FloodNet (398 labeled images, too few)
```

Trained model files (`.keras`) are not stored in this repository because of their size: [Google Drive](https://drive.google.com/drive/folders/1KhmDrqyTGToSXpUTvd6fh343oGHkmRE-?usp=sharing)

## Earlier Experiments

- **FloodNet (Rahnemoonfar et al., 2021):** 398 labeled UAV images with only 7 flooded images in the test set; results were unstable, so the dataset was changed.

## References

- B. Barz, K. Schröter, M. Münch, B. Yang, A. Unger, D. Dransch, J. Denzler. *Enhancing Flood Impact Analysis using Interactive Retrieval of Social Media Images.* Archives of Data Science, Series A, 5(1), 2018.
- B. Barz, K. Schröter, A.-C. Kra, J. Denzler. *Finding Relevant Flood Images on Twitter using Content-based Filters.* ICPR 2020 Workshops.
- J. Pereira, J. Monteiro, J. Silva, J. Estima, B. Martins. *Assessing flood severity from crowdsourced social media photos with deep neural networks.* Multimedia Tools and Applications, 79, 2020.
