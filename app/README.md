---
title: Curriculum YOLO Breast Ultrasound
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-nc-4.0
---

# Curriculum YOLO: breast tumour detection in ultrasound (demo)

Upload a breast ultrasound B-mode image. The model draws a box around the tumour and labels it benign or malignant.
**Research demo, not for clinical use.**

## Deploy this folder as a free Hugging Face Space

1. Run the notebook up to **Step 13**. Copy from `curriculum_yolo/outputs/deploy/` into this `app/` folder:
   - `best.onnx` → `app/best.onnx`
   - the images in `examples/` → `app/examples/`
2. Create an account at [huggingface.co](https://huggingface.co) and a new Space at [huggingface.co/new-space](https://huggingface.co/new-space): SDK **Gradio**, hardware **CPU basic (free)**.
3. Upload `app.py`, `requirements.txt`, `README.md` (this file, its header configures the Space), `best.onnx` and `examples/` with **Files → Add file → Upload files**. Or with git:

   ```bash
   git clone https://huggingface.co/spaces/<your-username>/<space-name>
   # copy the files in, then:
   git add . && git commit -m "Add demo" && git push
   ```
4. The Space builds for a minute or two, then the demo is live at `https://huggingface.co/spaces/<your-username>/<space-name>`.

## Run it on your own computer

```bash
pip install -r requirements.txt
python app.py        # then open http://127.0.0.1:7860
```

## Model and data

- Model: YOLOv5s, trained with the curriculum zoom×2 → zoom×3 → zoom×4 → full image, exported to ONNX.
- Paper: Park et al., *Appl. Sci.* 2025, 15, 10337. [doi:10.3390/app151910337](https://doi.org/10.3390/app151910337)
- Data: OASBUD, Piotrzkowska-Wróblewska et al., *Med. Phys.* 2017. [Zenodo 545928](https://zenodo.org/records/545928), licence CC BY-NC 4.0.
