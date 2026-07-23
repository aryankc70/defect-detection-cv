# Manufacturing Defect Detection with Transfer Learning

Fine-tunes ResNet-50 on the NEU Surface Defect Database (6 steel-surface defect classes) with targeted augmentation for class imbalance, plus Grad-CAM visualizations to inspect what the model actually looks at.

## Dataset
[NEU Surface Defect Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) — 1,800 grayscale images, 6 classes. Place under `data/NEU-DET/`.

## Quickstart
```bash
pip install -r requirements.txt
python src/train.py --epochs 15
python src/gradcam.py --image data/NEU-DET/validation/images/crazing_1.jpg
```

## Results

Fine-tuned ResNet-50 (ImageNet-pretrained) on the NEU-DET surface defect
dataset, 6 classes, 15 epochs on a Colab T4 GPU.

**Best validation accuracy: 99.44%** (357/360 correct)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| crazing | 1.00 | 1.00 | 1.00 |
| inclusion | 1.00 | 0.97 | 0.98 |
| patches | 1.00 | 1.00 | 1.00 |
| pitted_surface | 1.00 | 1.00 | 1.00 |
| rolled-in_scale | 1.00 | 1.00 | 1.00 |
| scratches | 0.97 | 1.00 | 0.98 |

A note on the high accuracy: this isn't leakage — NEU-DET is a small
(1,800 images), professionally curated industrial dataset with visually
distinct defect classes, and published benchmarks on this exact dataset
also report 98-100% with transfer-learned CNNs. The one soft spot:
**inclusion vs. scratches** is the single confusable pair (inclusion
recall 0.97, scratches precision 0.97) — likely 2 images where a
scratch-like inclusion pattern was misread as a scratch.

## Grad-CAM: where the model looks

![Scratches](docs/gradcam_scratches.jpg)
![Inclusion](docs/gradcam_inclusion.jpg)
![Crazing](docs/gradcam_crazing.jpg)

The heatmaps confirm the model isn't relying on background or edge
artifacts — activation concentrates on the actual defect texture (the
scratch line, the inclusion patch, the crazing crack network) for each
class.

## Why this project
My QA engineering background involved systematic visual/functional validation; this project automates the same inspection logic with a CNN, and Grad-CAM makes failures auditable — a must in real QA settings.
