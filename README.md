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
| Metric | Value |
|---|---|
| Val accuracy | _fill in_ |
| Macro F1 | _fill in_ |
| Weakest class | _fill in — discuss why_ |

## Why this project
My QA engineering background involved systematic visual/functional validation; this project automates the same inspection logic with a CNN, and Grad-CAM makes failures auditable — a must in real QA settings.
