# COM404 – CV-015: Iraqi Coin Recognition and Counting

**Student:** Ruba Hani Saleh  
**Project:** Iraqi Coin Recognition and Counting

This repository contains a compact, single-directory implementation. All project files are kept in the repository root so they can be selected together from a mobile file picker.

## Important status
The code is a working project template, not evidence of completed experiments. Add real Iraqi coin images and complete `annotations_template.csv` before training. Do not report invented accuracy values. The sample `scikit-image` coins image is only for testing segmentation; it is not Iraqi-coin training data.

## Dataset
- Collect at least 40 real images of Iraqi coins.
- Include at least 3 coin types/denominations.
- Photograph coins on a plain, contrasting background.
- Keep each image in the repository root (or update the image path in the CSV if you later choose another layout).
- Copy `annotations_template.csv` to `annotations.csv` and add one row per coin:
  `image_name,coin_id,coin_type,value_iqd`
- `coin_id` must be unique within each image.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python create_annotation_template.py
python train.py
python evaluate.py
python predict.py --image YOUR_IMAGE.jpg
```

`train.py` expects `annotations.csv` and image files in this directory. It splits by image to reduce image-level leakage. The model uses Otsu thresholding, morphology, connected components, shape/colour features and K-NN.

## Outputs
Generated files are written to this same directory: `coin_model.joblib`, `evaluation_metrics.csv`, `confusion_matrix.csv`, `predictions.csv`, and annotated prediction images.

## Limitations
Otsu segmentation can fail when coins touch, overlap, have shadows, or have low contrast. Inspect segmentation output and report these limitations. A stronger next step is watershed segmentation and more varied real photographs.

## Academic integrity
AI assistance was used to help draft and organize code and documentation. The student must understand, test, adapt, and explain the implementation. Results must come from the real dataset.
