# Curriculum Learning-Driven YOLO for Breast Tumour Detection in Ultrasound — a reproduction

Reproduction of **Park, Choi, Lee & Kim, "Curriculum Learning-Driven YOLO for Tumor Detection in Ultrasound Using Hierarchically Zoomed-In Images", *Applied Sciences* 2025, 15(19), 10337** ([paper](https://doi.org/10.3390/app151910337), [official code](https://github.com/parkyh2024/Curriculum-YOLO-for-Tumor-Detection)), done for a Machine Vision course (M.Sc. Biomedical Engineering).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vahid-karami/Curriculum-Learning-Driven-YOLO-for-Tumor-Detection-in-Ultrasound/blob/main/notebooks/curriculum_yolo_oasbud.ipynb)

## The idea

YOLOv5s is trained in four stages, from easy to hard. Each stage starts from the best weights of the previous one:

```
zoom×2 crop  →  zoom×3 crop  →  zoom×4 crop  →  full image
(tumour fills the image)              (tumour is small, lots of background)
```

It is compared with standard training (200 epochs on full images).

## Pipeline

1. **Data:** OASBUD, 100 breast lesions (52 malignant, 48 benign), 2 scans each, stored as **raw RF signals** with expert tumour masks.
2. **RF → B-mode:** Hilbert envelope → log compression (50 dB) → resize to the true physical aspect ratio.
3. **Labels:** expert mask → bounding box, class benign/malignant.
4. **Split by lesion** (65/15/20), so the two scans of one tumour never end up in both training and test.
5. **Curriculum datasets:** aspect-preserving 640×640 letterbox; zoom×2/3/4 crops around the tumour.
6. **Training:** Standard (200 epochs) vs Curriculum (70 epochs per stage), several random seeds.
7. **Evaluation:** precision, recall, mAP50 on the test lesions' full images, compared with the paper's Table 3.
8. **Deployment:** ONNX export + a Gradio web demo (Hugging Face Spaces).

## Results

_Fill in after running the notebook (from `outputs/comparison_with_paper.csv`)._

| Method | Precision (ours) | Precision (paper) | Recall (ours) | Recall (paper) | mAP50 (ours) | mAP50 (paper) |
|---|---|---|---|---|---|---|
| Trad_YOLO | | 0.927 ± 0.052 | | 0.843 ± 0.051 | | 0.905 ± 0.039 |
| CL_YOLO_70 | | 0.878 ± 0.061 | | 0.847 ± 0.064 | | 0.888 ± 0.043 |

## How to run

**Google Colab (recommended):** open the notebook with the badge above, choose *Runtime → Change runtime type → T4 GPU*, then *Run all*. Results are saved to Google Drive (`MyDrive/curriculum_yolo`), so a disconnect loses nothing: rerun and finished runs are skipped.

**Kaggle:** *New Notebook → File → Import Notebook → GitHub*, paste this repository's URL, turn on *GPU T4* and *Internet* in the settings, then *Run all*.

**Demo:** see [`app/README.md`](app/README.md).

## Repository layout

```
notebooks/curriculum_yolo_oasbud.ipynb   the whole project, step by step
app/app.py                               Gradio demo (ONNX, CPU only)
app/requirements.txt                     demo dependencies
app/README.md                            Hugging Face Space config + deploy steps
```

## Differences from the paper

- The paper starts from B-mode images and does not describe how they were made. Here they are reconstructed from the raw RF data.
- Split by lesion and shared by all stages. The official code splits each stage's images separately, image by image.
- Fewer seeds than the paper's 20, to fit free Colab.
- The "original vs resized" experiment (Table 2) is not repeated, because all reconstructed images have the same size.

## Data licence and citation

OASBUD is licensed **CC BY-NC 4.0**: non-commercial use only, and the authors must be cited. The dataset is **not** included in this repository. The notebook downloads it from [Zenodo](https://zenodo.org/records/545928).

```bibtex
@article{park2025curriculum,
  title   = {Curriculum Learning-Driven YOLO for Tumor Detection in Ultrasound Using Hierarchically Zoomed-In Images},
  author  = {Park, Yu Hyun and Choi, Hongseok and Lee, Ki-Baek and Kim, Hyungsuk},
  journal = {Applied Sciences}, volume = {15}, number = {19}, pages = {10337}, year = {2025},
  doi     = {10.3390/app151910337}
}
@article{piotrzkowska2017oasbud,
  title   = {Open access database of raw ultrasonic signals acquired from malignant and benign breast lesions},
  author  = {Piotrzkowska-Wr{\'o}blewska, Hanna and Dobruch-Sobczak, Katarzyna and Byra, Michal and Nowicki, Andrzej},
  journal = {Medical Physics}, volume = {44}, number = {11}, pages = {6105--6109}, year = {2017},
  doi     = {10.1002/mp.12538}
}
```
