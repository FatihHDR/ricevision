# RiceVision BD 🌾

**Deep Learning Final Exam — Image Classification of 38 Bangladeshi Rice Varieties**

A responsive web app that identifies the variety of a rice grain from a photo. It compares two transfer-learning models (**MobileNetV2** and **ResNet50**), offers a softmax-averaged **ensemble**, and explains every prediction with a **Grad-CAM** heatmap.

- **Live demo (frontend):** `https://<your-frontend-url>` — replace with the deployed React frontend URL (see [Live Demo Link](#5-live-demo-link)).
- **API backend:** `https://ricevision-api.vyg.re` ([health](https://ricevision-api.vyg.re/api/health), [compare](https://ricevision-api.vyg.re/api/compare)).
- **Frontend repository:** `https://github.com/FatihHDR/ricevision-fe` (React 19 + Vite, glassmorphism UI).
- **Model weights:** `https://huggingface.co/HaydenHDR/ricevision-bd-models` (MobileNetV2 + ResNet50 + reports).
- **Dataset:** [An Extensive Image Dataset for Classifying Rice Varieties in Bangladesh — Mendeley Data](https://data.mendeley.com/datasets/2fgv99854n/1) (CC BY 4.0, DOI: `10.17632/2fgv99854n.1`). Free Hugging Face dataset mirror: `https://huggingface.co/datasets/HaydenHDR/ricevision-bd-dataset` (uploaded with `scripts/upload_dataset_hf.py`).

---

## 1. Project Description

Rice is the staple crop of Bangladesh and many rice varieties look very similar to the naked eye. Manual identification is slow and needs an expert. **RiceVision BD** lets a farmer, trader, student or quality inspector upload a grain photo (or take one with a phone camera) and get:

- the top-1 predicted variety with confidence and a top-5 probability bar chart,
- a Grad-CAM heatmap showing which image regions drove the decision,
- a side-by-side comparison of MobileNetV2, ResNet50 and the ensemble on the same image,
- a model comparison page with test metrics, confusion matrices, per-class F1, tuning experiments and Grad-CAM examples.

### Objectives

1. Build and compare two different deep learning models on a 38-class rice image dataset.
2. Explain results with relevant metrics, error analysis and Grad-CAM.
3. Deploy a responsive public web app with prediction visualization and XAI.
4. Deliver a clean GitHub repository and README that meet every exam requirement.

### Dataset

| Item | Detail |
| --- | --- |
| Name | An Extensive Image Dataset for Classifying Rice Varieties in Bangladesh |
| Source | Mendeley Data, <https://data.mendeley.com/datasets/2fgv99854n/1> |
| Version / DOI | V1, `10.17632/2fgv99854n.1` |
| Licence | CC BY 4.0 |
| Original images | 19,000 images (640×480), **38 classes, exactly 500 images per class** |
| Author-augmented part | 76,000 images provided by the authors — **not used** (the original set already exceeds the 5,000-image minimum) |
| Split | Stratified 70 / 15 / 15 → 13,299 train / 2,850 validation / 2,851 test, seed 42 |

**Citation**

> Md Tahsin, Md. Mafiul Hasan Matin, Mashrufa Khandaker, Redita Sultana Reemu, Mehrab Islam Arnab, Mohammad Rifat Ahmmad Rashid, Md Mostofa Kamal Rasel, Mohammad Manzurul Islam, Maheen Islam, Sawkat Ali (2024). *An Extensive Image Dataset for Classifying Rice Varieties in Bangladesh* [Data set]. Mendeley Data, V1. https://doi.org/10.17632/2fgv99854n.1

**Dataset decisions (verified in `notebooks/01_eda.ipynb`)**

- Use only the original images, so the 1:4 augmentation-ratio rule is never an issue. Light augmentation is applied **on the fly during training only**.
- EDA confirms 38 classes × 500 images = 19,000, perfectly balanced.
- 11,500 files are JPEG and 7,500 are PNG (RGBA) even though all use `.jpg` filenames. The pipeline decodes by content (`tf.io.decode_image`), not by extension, and converts to 3-channel RGB.
- The 15% test split is untouched during tuning and training; all model selection uses the validation split only.

### Features (PRD requirement mapping)

| Requirement | Implementation |
| --- | --- |
| Upload JPG/PNG or pick a built-in sample | Drag-and-drop / file picker + 8 test-set samples (`app/samples/`) |
| Choose model | Radio picker: MobileNetV2, ResNet50, Ensemble |
| Top-1 + top-5 chart | Result card with top-5 probability bars |
| Grad-CAM overlay | Grad-CAM on the last convolutional layer, with original/Grad-CAM toggle |
| Input validation | Client and server checks for file type, size (≤ 8 MB), unreadable/empty/tiny images with friendly messages |
| Responsive layout | CSS grid/flex layout tested on desktop and phone widths |
| Model comparison page | `/compare`: metric table, tuning table, findings, figures |
| Side-by-side models | Three clickable model cards on the identify page |
| Variety info card | Shows the dataset variety name only (no invented facts) |
| Camera capture | Mobile camera input (`capture="environment"`) |
| Low-confidence warning | Shown when top-1 probability < `RICEVISION_LOW_CONFIDENCE_THRESHOLD` (default 60%); message explicitly warns that the image may be unrelated / not a rice grain |

### Repository structure

```
ricevision-bd/
├── README.md
├── requirements.txt              # all deps (training + app), pinned
├── requirements-app.txt          # lean inference deps for Docker Space
├── Dockerfile                    # Hugging Face Spaces (Docker, port 7860)
├── .dockerignore
├── .gitignore
├── app/
│   ├── app.py                    # Flask routes + API
│   ├── utils.py                  # validation, preprocessing, model registry, Grad-CAM
│   ├── templates/                # base, index, compare, error
│   ├── static/                   # style.css, app.js
│   └── samples/                  # 8 test-set sample JPEGs + samples.json
├── src/
│   ├── config.py                 # paths, constants, class names
│   ├── data.py                   # dataset scan, stratified split, tf.data pipeline
│   ├── preprocess.py             # model preprocessing + training augmentation
│   ├── models.py                 # MobileNetV2 / ResNet50 builders, unfreeze, loading
│   ├── training.py               # compile/fit helpers, callbacks, checkpoints
│   ├── tuning.py                 # LR / dropout / unfrozen-layer tuning trials
│   ├── evaluation.py             # metrics, confusion analysis, report figures
│   ├── gradcam.py                # Grad-CAM heatmaps and overlays
│   ├── samples.py                # export test-set sample images for the app
│   └── hub.py                    # optional Hugging Face Hub weight download
├── notebooks/
│   ├── notebook_setup.py         # local/Colab/VS Code Colab runtime helper (HF Dataset/Hub + Drive)
│   ├── notebook_config.json      # repo URL + HF dataset/models repo ids (edit once)
│   ├── 01_eda.ipynb
│   ├── 02_train_mobilenetv2.ipynb
│   ├── 03_train_resnet50.ipynb
│   └── 04_evaluation_gradcam.ipynb
├── models/                       # class_names.json + trained .keras models (ResNet50 gitignored, Hub-hosted)
├── reports/
│   ├── figures/                  # EDA, curves, confusion matrices, F1, Grad-CAM
│   ├── metrics.csv
│   ├── experiments.csv
│   ├── findings.json
│   └── history_*.json
├── scripts/
│   ├── upload_dataset_hf.py      # upload Original.zip to a free HF dataset repo
│   ├── pull_hf_artifacts.py      # pull models/reports synced to HF Hub into local repo
│   ├── update_readme_results.py  # rebuild README results block from reports/*
│   └── deploy_hf.py              # upload weights to HF Hub + deploy Space
└── data/                         # dataset (gitignored): Original.zip / Original/
```

---

## 2. Installation Steps

### Requirements

- Python 3.12 (3.10+ should work), ~8 GB free disk for the dataset and caches.
- For training: Google Colab free with a T4 GPU (recommended; PRD plan).
- For local inference: CPU is fine.

### Local setup

```bash
git clone https://github.com/FatihHDR/ricevision.git
cd ricevision

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Download the dataset** from [Mendeley Data](https://data.mendeley.com/datasets/2fgv99854n/1) → download `Original.zip` (1.5 GB) → extract so the layout is:

```
data/Original/<one folder per variety>/<images>.jpg
```

```bash
# from the repository root
unzip data/Original.zip -d data
```

**Run the web app locally** (after training and exporting models, see below):

```bash
python app/app.py
# open http://localhost:5000
```

The app starts even without trained models; prediction requests return a friendly message until `models/mobilenetv2.keras`, `models/resnet50.keras` and `models/class_names.json` exist.

**Run the React frontend (glassy UI) locally** in a second terminal:

```bash
git clone https://github.com/FatihHDR/ricevision-fe.git
cd ricevision-fe
npm install --include=dev
npm run dev
# open http://localhost:5173 (calls the Flask API at http://localhost:5000)
```

For production the frontend `.env.production` sets `VITE_API_BASE=https://ricevision-api.vyg.re`; `npm run build` outputs the static `dist/` folder. If the API URL changes, update `.env.production` and rebuild.

### Put the dataset on Hugging Face (recommended for Colab / VS Code Colab)

Google Drive works in browser Colab, but the **VS Code Google Colab extension runs the notebook kernel on a remote Colab server that cannot read your local files**. A free public Hugging Face **dataset repo** solves this cleanly: the notebook downloads `Original.zip` itself, and the same setup works in browser Colab too.

1. Authenticate locally: `hf auth login` (or `export HF_TOKEN=...`).
2. Upload your `data/Original.zip` once to a free public dataset repo:

   ```bash
   python scripts/upload_dataset_hf.py --repo-id <username>/ricevision-bd-dataset
   ```

   The script creates the dataset repo, uploads `Original.zip` (~1.5 GB) plus a dataset card/citation. If you prefer not to zip (uploading the extracted images instead), the notebook also supports a snapshot download of either `Original/<38 classes>/*.jpg` or the 38 class folders directly at the repo root; zipping is still recommended because 19,000 small files download much more slowly than one archive.

   The HF Dataset Viewer may show *“The dataset viewer is not available for this split”* for `Original.zip` — that is expected, because the viewer only previews supported data formats, not a zip archive. It does not affect the notebooks, which download the file directly. The dataset card sets `viewer: false`; to update just the card later run `python scripts/upload_dataset_hf.py --repo-id <username>/ricevision-bd-dataset --card-only`.
3. Edit `notebooks/notebook_config.json` once and commit/push it:

   ```json
   {
     "repo_url": "https://github.com/<username>/ricevision-bd.git",
     "hf_dataset_repo": "<username>/ricevision-bd-dataset",
     "hf_models_repo": "<username>/ricevision-bd-models",
     "use_google_drive": false
   }
   ```

   - `hf_dataset_repo` → notebooks download/extract `Original.zip` into fast local `/content/ricevision/data` (or reuse the HF snapshot).
   - `hf_models_repo` (recommended) → notebooks restore missing `models/` + `reports/` at startup and sync them at the end (`persist_outputs(env)`), so a remote Colab runtime that resets does not lose progress. It is the same free model repo used by the app's `RICEVISION_HUB_REPO`.
   - Values in the first notebook cell or env vars (`RICEVISION_REPO_URL`, `RICEVISION_HF_DATASET`, `RICEVISION_HF_MODELS_REPO`, `RICEVISION_USE_DRIVE=1`) override the JSON file; when you fill them in the first cell, the effective config is written back into `notebooks/notebook_config.json` in the runtime for the next notebooks.

### Training and evaluation on Colab GPUs

Two supported ways to get a Colab T4 machine:

- **Browser Colab:** open the notebook, **Runtime → Change runtime type → T4 GPU**. Use the HF dataset config above, or put `Original.zip` at `MyDrive/ricevision/Original.zip` and set `"use_google_drive": true`.
- **VS Code Google Colab extension:** install the Google **Colab** extension in VS Code, open the notebook, and select the **Colab** kernel/runtime (choose a T4 GPU runtime). Because the remote kernel cannot read local files, push this repo to GitHub first and set `REPO_URL` in the first cell of the first notebook you run — it clones to `/content/ricevision`; later notebooks reuse that clone. Dataset and artifact persistence come from the Hugging Face repos in `notebook_config.json`.

### Deploy on your own VPS (8 GB+ RAM)

A complete API-only server setup (Gunicorn + systemd + nginx on e.g. `https://ricevision-api.vyg.re`, with the React frontend hosted separately as static files pointing `VITE_API_BASE` at the API) is in [`deploy/DEPLOY_SERVER.md`](deploy/DEPLOY_SERVER.md), with templates in `deploy/ricevision-api.service` and `deploy/nginx-ricevision.conf`. It works on any small Linux VPS with SSH access and needs no paid hosting. Never start Gunicorn with `--preload` for this TensorFlow app — it deadlocks the first prediction.

### Deployment note (2026 free-tier update)

Hugging Face now requires a PRO subscription to create new Docker/Gradio Spaces on the free `cpu-basic` tier (Static Spaces remain free). The Flask backend and the React frontend can still be hosted for free separately: deploy the Flask API on any free Python/Docker host (for example Render's free web service) and the `glassy-dashboard` React frontend as a static site (Render static site, Cloudflare Pages, Netlify, or a Hugging Face **Static** Space) with `VITE_API_BASE` pointing to the deployed API. The app exposes CORS headers on `/api/*` (configurable via `RICEVISION_CORS_ORIGIN`) and provides a JSON `/api/compare` endpoint for the custom frontend.

> **Important:** do **not** run `pip install -r requirements.txt` inside Colab — it pins `tensorflow-cpu`, which would replace Colab's GPU-enabled TensorFlow. Colab already includes TensorFlow, pandas, scikit-learn, matplotlib and seaborn, which is everything the training notebooks need.

Run the notebooks in order:

   | Notebook | Purpose | Outputs |
   | --- | --- | --- |
   | `01_eda.ipynb` | Verify 38 classes / 19,000 images, balance, formats, stratified split, export app samples | `reports/eda_summary.json`, `reports/figures/*`, `app/samples/*`, `models/class_names.json` |
   | `02_train_mobilenetv2.ipynb` | Optional quick tuning trials + head training + fine-tuning | `models/mobilenetv2.keras`, `reports/history_mobilenetv2.json`, `reports/experiments.csv` |
   | `03_train_resnet50.ipynb` | Same recipe for ResNet50 | `models/resnet50.keras`, `reports/history_resnet50.json`, `reports/experiments.csv` |

   **Both 02 and 03 are mandatory** — the exam requires two different models (MobileNetV2 and ResNet50). Notebook 04 and the deploy script expect both `models/mobilenetv2.keras` and `models/resnet50.keras`; `scripts/deploy_hf.py` refuses to deploy with only one model unless you explicitly pass `--allow-partial`.
   | `04_evaluation_gradcam.ipynb` | Test metrics, ensemble, confusion matrices, curves, Grad-CAM, README results block | `reports/metrics.csv`, `reports/findings.json`, `reports/figures/*`, updated README results |

   The first cell finds or clones the project, restores missing models/reports from `hf_models_repo` (and/or Drive), and downloads the dataset from `hf_dataset_repo` (or Drive/local). Checkpoints go to Drive when Google Drive is enabled, otherwise to local `checkpoints/`. At the end of every notebook, `persist_outputs(env)` syncs `models/` and `reports/` to the configured HF model repo and/or Drive. If the remote runtime has no Hugging Face token yet, authenticate once in a cell and re-run the last cell:

   ```python
   from huggingface_hub import login
   login()  # paste a token with write access; stored for this runtime
   ```

   (Or set the `HF_TOKEN` environment variable before starting the kernel.)

After notebook 04 finishes, pull the synced models/reports into your local clone and commit them:

   ```bash
   python scripts/pull_hf_artifacts.py --models-repo <username>/ricevision-bd-models --overwrite
   python scripts/update_readme_results.py  # refresh README results block from reports/
   ```

   (Or copy them from Google Drive / the Colab project if you used Drive.) `models/mobilenetv2.keras` (~21 MB) can be committed directly; `models/resnet50.keras` is gitignored because it exceeds GitHub's 100 MB file limit — it stays on Hugging Face Hub and is downloaded by the deployed Space. `reports/` contains the figures, metrics and findings the comparison page and README need.

### Troubleshooting

- **`ModuleNotFoundError: No module named 'notebook_setup'`** — the `notebooks/` folder is missing from the GitHub clone used by the Colab runtime. Commit and push `notebooks/` (including `notebook_setup.py` and `notebook_config.json`), then re-run the first cell: it tries `git -C /content/ricevision pull --ff-only` automatically, or delete `/content/ricevision` so the notebook re-clones your latest repo.

Notebooks can also be executed locally after `pip install -r requirements.txt` and dataset extraction, e.g.:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

To skip the tuning trials inside notebook 02/03, set `RUN_TUNING = False` in the settings cell.

---

## 3. Model Description

### Why transfer learning, and why these two models?

With 13,299 training images across 38 visually similar classes, training a CNN from scratch would overfit and waste Colab time. Transfer learning from ImageNet gives strong low-level texture features immediately, and the two backbones represent two useful points on the accuracy / size / speed trade-off:

| Model | Role | Backbone | ImageNet weights | Notes |
| --- | --- | --- | --- | --- |
| **MobileNetV2** | Lightweight model (app default) | Depthwise-separable CNN | `imagenet` | Small `.keras` file (~21 MB), fast on CPU, fits free hosting comfortably |
| **ResNet50** | Heavier baseline | Residual CNN | `imagenet` | More capacity; `.keras` file can exceed 100 MB, so weights are hosted on Hugging Face Hub for the live demo |

### Preprocessing and augmentation

- **Input:** RGB, bilinear resize to **224×224** (the PRD default; raised from the first 160×160 experiment to preserve fine grain texture for 38-class discrimination). The Flask API reads each model's input shape (`model_image_size`) so 160px legacy checkpoints and 224px retrained checkpoints both work.
- **Model-specific preprocessing:** `keras.applications.mobilenet_v2.preprocess_input` (scales to [-1, 1]) and `keras.applications.resnet50.preprocess_input` (Caffe-style BGR mean subtraction). The exact same helper (`src/preprocess.py`) is used by training and by the Flask app.
- **Decoding:** `tf.io.decode_image(..., channels=3)` handles both JPEG and the PNG-in-`.jpg` files; all images are forced to RGB.
- **Training-only augmentation** (`tf.data` on-the-fly, no augmented files saved): horizontal flip, small rotation (±0.08), zoom (0.1), translation (0.08), brightness (0.08) and contrast (0.1) jitter. No vertical flip or shear; the EDA sample grid shows grains in varied orientations within each variety, so horizontal flip is safe. Jitter is kept moderate to preserve fine-grained colour/texture cues; validation/test images are never augmented.
- **Data pipeline:** resized uint8 images are cached once on disk (`data/cache/`) and shared by both models, then shuffled/augmented/prefetched with `tf.data` (`AUTOTUNE`, batch 32).

### Training recipe (both models)

1. **Stage 1 — frozen backbone + new head:** global average pooling → dropout → dense softmax with 38 outputs. Adam, learning rate `3e-3` (tuning showed this beats `1e-3`), label smoothing `0.05`, dropout `0.3` (MobileNetV2) / `0.4` (ResNet50), max 12 epochs.
2. **Stage 2 — full fine-tune (backbone + BatchNorm):** rebuild the functional model with `training=True` on the backbone so BatchNorm running statistics can adapt from ImageNet to the rice-microscopy domain, copy the stage-1 weights, unfreeze the **entire backbone including BatchNorm** and fine-tune with Adam at `5e-5` for up to 20 epochs.
3. **Callbacks:** `ModelCheckpoint` (best `val_accuracy`, saved every epoch to Drive checkpoints when Google Drive is enabled, otherwise local `checkpoints/`; final models are synced to HF Hub/Drive at the end), `EarlyStopping` (patience 5, restores best validation weights), `ReduceLROnPlateau` (factor 0.3, patience 2, min LR `1e-6`), `CSVLogger`.
4. **Hardware / precision:** Colab T4 GPU, mixed precision (`mixed_float16`) with a `float32` output layer for stable softmax, batch size 32, fixed seed 42.
5. **Reproducibility:** fixed seeds in split and training; pinned versions in `requirements.txt`; split manifest written by notebook 01 (`reports/split_manifest.csv`, gitignored due to size).

### Diagnosis of the first run and anti-overfitting changes

The first run used 160×160 input, a frozen BatchNorm backbone with only the last 30/20 layers unfrozen, head LR `1e-3` and 8 fine-tune epochs. Its history showed both problems: a large train–val gap (train accuracy 63–68% vs validation 38–50%, validation loss much higher than train loss = **overfitting**) while MobileNetV2 fine-tune validation accuracy was still rising at the last epoch (**under-trained / not converged**). Some classes collapsed (e.g. ResNet50 recall 0 for BD49/BD51/BD70). The updated recipe above addresses both sides:

- **More capacity/domain adaptation:** 224×224 input, full backbone fine-tune including BatchNorm, longer fine-tune (20 epochs), higher head LR `3e-3` (already best in the tuning table) and `5e-5` fine-tune LR.
- **Overfitting control:** label smoothing `0.05`, dropout `0.3/0.4`, moderate on-the-fly augmentation (translation/contrast added), early stopping with patience 5 restoring the best validation checkpoint, and ReduceLROnPlateau. The test set stays untouched until notebook 04; model selection uses validation only.
- **Monitoring:** notebook 04 plots train/val curves and per-class F1; if the train–val gap widens again, reduce `FT_LR`, increase dropout/label smoothing or freeze the earlier backbone blocks; if both train and val are still improving at the epoch limit, unfreeze longer/increase epochs.

### Accuracy-improvement experiments

Notebooks 02 and 03 include a compact tuning section (`src/tuning.py`) that runs short trials on a stratified **25% subset of the training split** and records every trial in `reports/experiments.csv` (also shown on the `/compare` page):

- **Learning rate:** 3 values — `1e-3`, `3e-3`, `1e-2` (head training).
- **Dropout:** 3 values — `0.2`, `0.3`, `0.4` (head training).
- **Fine-tune scope:** 2 values — last `30` layers vs the full backbone (head + short fine-tune, BatchNorm trainable).
- The best settings are applied to the full-data final training; the tuning subset is never the test set.

### Ensemble

The ensemble averages the softmax probability vectors of MobileNetV2 and ResNet50 and takes the argmax (and top-5). It needs both models loaded; if one model is missing, the app still serves the available model.

### Grad-CAM (XAI)

Grad-CAM is computed on each backbone's last convolutional layer:

- MobileNetV2: `out_relu`
- ResNet50: `conv5_block3_out`

`src/gradcam.py` wraps the backbone up to that layer, computes gradients of the predicted class score, pools them, applies ReLU, normalizes to [0, 1], and overlays a jet heatmap on the original image. The app shows the overlay for the selected model (and for both models via a toggle when Ensemble is selected); notebook 04 saves grids with correct and incorrect test examples.

---

## 4. Results and Analysis

All numbers below come from the **held-out 2,851-image test split** (never used during tuning or training). Metrics include accuracy, macro and weighted precision/recall/F1, per-class F1, row-normalized confusion matrices, model size, parameter count, training time and CPU inference latency per image. Raw files: `reports/metrics.csv`, `reports/findings.json`, `reports/per_class_*.csv`, `reports/figures/`.

<!-- RESULTS:START -->
| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Parameters | Size | Training time | CPU latency / image |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MobileNetV2 | 51.21% | 62.24% | 51.21% | 47.66% | 47.67% | 2,306,662 | 21.3 MB | 25m 18s | 157 ms |
| ResNet50 | 49.77% | 55.65% | 49.76% | 45.01% | 45.02% | 23,665,574 | 159.6 MB | 35m 00s | 235 ms |
| Ensemble (softmax average) | 53.77% | 65.81% | 53.76% | 49.43% | 49.44% | — | — | — | — |

**Key findings:** MobileNetV2 leads on accuracy (51.21%); the ensemble reaches 53.77%.

- Test accuracy on 2,851 images: MobileNetV2 51.21% vs ResNet50 49.77% (macro F1 47.66% vs 45.01%).
- Softmax-averaged ensemble: 53.77% accuracy, 49.43% macro F1.
- MobileNetV2 is 21.3 MB and 157 ms/image on CPU; ResNet50 is 159.6 MB and 235 ms/image.
- Higher-capacity ResNet50 trained in 35m 00s vs MobileNetV2 in 25m 18s.
- Hardest variety by mean F1: BD49 (MobileNetV2 0.07, ResNet50 0.00).
- Most confused pair for MobileNetV2: Binadhan16 → Binadhan26 (48 test images).

**Hardest varieties (lowest mean F1 across both models):** BD49 (MobileNetV2 0.07, ResNet50 0.00), Binadhan21 (MobileNetV2 0.05, ResNet50 0.03), BD51 (MobileNetV2 0.08, ResNet50 0.00), Binadhan16 (MobileNetV2 0.14, ResNet50 0.00), BD70 (MobileNetV2 0.19, ResNet50 0.00).

### Written analysis

MobileNetV2 achieved the higher test accuracy of the two single models by 1.44 percentage points (51.21% vs 49.77%). The softmax-averaged ensemble improved on the best single model by 2.56 percentage points (53.77%).

MobileNetV2 was faster on CPU (1.5x difference in median latency), and the two models differ substantially in size (21.3 MB vs 159.6 MB), which matters for free CPU hosting. A heavier backbone can fit finer grain-texture cues, but it also overfits more easily on 350 training images per class and costs more memory and latency.

The hardest varieties were BD49, Binadhan21, BD51, Binadhan16, BD70 (lowest mean F1). These classes likely share similar grain colour, shape or texture; per-class recall and Grad-CAM examples below show where the models look and what could improve next (more consistent backgrounds, stronger fine-tuning or higher input resolution).

**Most confused variety pairs (test set, top 5 per model):**

- **MobileNetV2:** Binadhan16 → Binadhan26 (48); Binadhan10 → Binadhan8 (48); BD57 → BD87 (43); Binadhan21 → Binadhan26 (42); Binadhan14 → Binadhan26 (36)
- **ResNet50:** Binadhan16 → Binadhan26 (59); Binadhan14 → Binadhan26 (57); Binadhan21 → Binadhan26 (51); Binadhan11 → Binadhan26 (50); BD30 → BD85 (36)

### Training curves

![MobileNetV2 training curves](reports/figures/training_curves_mobilenetv2.png)

![ResNet50 training curves](reports/figures/training_curves_resnet50.png)

### Confusion matrices (row-normalized, 38 classes)

![MobileNetV2 confusion matrix](reports/figures/confusion_matrix_mobilenetv2.png)

![ResNet50 confusion matrix](reports/figures/confusion_matrix_resnet50.png)

![Ensemble confusion matrix](reports/figures/confusion_matrix_ensemble.png)

### Per-class F1 and model comparison

![MobileNetV2 per-class F1](reports/figures/per_class_f1_mobilenetv2.png)

![ResNet50 per-class F1](reports/figures/per_class_f1_resnet50.png)

![Model comparison](reports/figures/model_comparison.png)

### Grad-CAM examples (correct and incorrect test predictions)

![MobileNetV2 Grad-CAM examples](reports/figures/gradcam_examples_mobilenetv2.png)

![ResNet50 Grad-CAM examples](reports/figures/gradcam_examples_resnet50.png)
<!-- RESULTS:END -->

### How to read the results

- **Accuracy vs macro F1:** macro F1 weights all 38 varieties equally (the dataset is balanced), so it is the stricter headline metric; weighted F1 should be close to accuracy.
- **Model size / latency:** these decide which model is the default on the free CPU host. MobileNetV2 is expected to be much smaller and faster; ResNet50 trades that for capacity.
- **Overfitting check:** compare train vs validation accuracy/loss curves; fine-tuning should improve validation but widening train–val gap signals overfitting.
- **Confusion analysis:** the most confused pairs are listed in `reports/findings.json` and the `/compare` page; visually similar grain colour/shape/texture explains most errors.
- **Ensemble:** softmax averaging usually stabilizes borderline predictions; notebook 04 reports whether it beats the best single model.
- **Grad-CAM:** heatmaps show whether the model looks at the grain (good) or background/lighting artifacts (a warning). Examples for correct and incorrect test predictions are saved in `reports/figures/gradcam_examples_*.png`.

---

## 5. Live Demo Link

| Component | Link |
| --- | --- |
| **Frontend web app (live demo)** | `https://<your-frontend-url>` — replace with your deployed React frontend URL |
| **API backend** | <https://ricevision-api.vyg.re> |
| **API health** | <https://ricevision-api.vyg.re/api/health> |
| **Frontend source** | <https://github.com/FatihHDR/ricevision-fe> |
| **Model weights & reports (HF Hub)** | <https://huggingface.co/HaydenHDR/ricevision-bd-models> |
| **Dataset (HF Dataset mirror)** | <https://huggingface.co/datasets/HaydenHDR/ricevision-bd-dataset> |

### Deployment architecture

- **Frontend:** custom React 19 + Vite app (`glassy-dashboard` / `ricevision-fe`) with a responsive glassmorphism UI, hosted as static files (`dist/`). It calls the API cross-origin; the API sends CORS headers on `/api/*` (`RICEVISION_CORS_ORIGIN`, default `*`).
- **Backend:** Flask + Keras API on a Linux VPS, run with Gunicorn + systemd and nginx as an API-only reverse proxy (`RICEVISION_API_ONLY=1`), with both MobileNetV2 and ResNet50 models loaded once (~1 GB RAM). The API exposes `/api/health`, `/api/samples`, `/api/predict` (multipart upload or sample) and `/api/compare`. Step-by-step VPS instructions are in [`deploy/DEPLOY_SERVER.md`](deploy/DEPLOY_SERVER.md); templates are in `deploy/ricevision-api.service` and `deploy/nginx-ricevision.conf`.
- **Weights:** `models/resnet50.keras` is gitignored (167 MB) and stored on Hugging Face Hub; `RICEVISION_HUB_REPO=HaydenHDR/ricevision-bd-models` lets the API download missing weights on startup. The Flask templates in `app/templates/` remain available as a local fallback UI at `http://localhost:5000` when `RICEVISION_API_ONLY` is not set.

> **Note (2026):** Hugging Face requires a PRO subscription to create new Docker/Gradio Spaces on the free `cpu-basic` tier (Static Spaces remain free). The `scripts/deploy_hf.py` helper is kept for accounts with PRO, but the live deployment uses the VPS API + static React frontend described above.

### Screenshots

![RiceVision BD identify page — desktop](docs/screenshots/identify-desktop.png)

![RiceVision BD prediction result with top-5 probabilities and Grad-CAM](docs/screenshots/identify-result.png)

![RiceVision BD model comparison page](docs/screenshots/compare-desktop.png)

![RiceVision BD identify page — mobile](docs/screenshots/identify-mobile.png)

---

## 6. Reproducibility

- **Seeds:** `SEED = 42` (`src/config.py`) for stratified split, shuffling, augmentation and model initialization; tagged versioned inputs; split sizes fixed (13,299 / 2,850 / 2,851).
- **Pinned dependencies:** `requirements.txt` (training + app) and `requirements-app.txt` (inference-only for Docker).
- **No data leakage:** test split untouched until notebook 04; tuning on a stratified 25% train subset only; model checkpoints selected on validation accuracy.
- **Deterministic split helper:** `src/data.py::create_splits` — used identically by notebooks 02–04 and sample export.
- **Clean notebooks:** notebook 01 was executed end-to-end in this repository; notebooks 02–04 are self-contained Colab-ready scripts (run in order 01 → 02 → 03 → 04).

---

## 7. Demo Q&A Preparation

- **Why this dataset / why 38 classes is harder?** 19,000 balanced 640×480 images across 38 varieties; more classes means many fine-grained, visually similar pairs and a 38-way softmax instead of a few easy classes.
- **Why transfer learning and these models?** ImageNet features transfer well to texture classification; MobileNetV2 tests the efficient-CNN trade-off, ResNet50 provides a higher-capacity baseline.
- **Which model won and why?** See the metric table in section 4 — higher capacity can improve accuracy but costs size and CPU latency; MobileNetV2 is the pragmatic choice for free hosting.
- **Which varieties were confused?** The `hardest_classes` and `top_confused` tables in section 4 and `/compare` list the lowest-F1 varieties and most frequent true→predicted pairs.
- **How did you prevent overfitting / leakage?** Stratified fixed-seed split, test set untouched, validation-based early stopping/checkpointing, light on-the-fly augmentation, dropout, and limited fine-tuning of the last layers with a low learning rate.
- **What does Grad-CAM show?** A heatmap of pixels that contributed most to the predicted class; correct examples should focus on the grain, while incorrect examples often reveal background/shadow cues.
- **Deployment limitations?** Lighting, background, grain size/quality, single-grain assumption, CPU latency and free-tier cold starts; no invented facts about varieties are shown in the app.

---

## References

1. Md Tahsin et al. (2024). *An Extensive Image Dataset for Classifying Rice Varieties in Bangladesh*. Mendeley Data, V1. <https://doi.org/10.17632/2fgv99854n.1> (CC BY 4.0).
2. Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
3. He, K. et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
4. Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
