---
title: AgriVision WeedAI
emoji: 🌱
colorFrom: green
colorTo: green
sdk: docker
app_port: 7860
short_description: YOLO and CNN crop and weed detection
---

# AgriVision WeedAI — Deep Learning Weed Detection & Classification

Full-stack web application built with **React + TypeScript + Tailwind CSS** and **FastAPI** for multi-class crop and weed detection using **YOLOv11s** and **MobileNetV2 CNN** trained on `Project-AgML/weed_crop_detection`.

## Model Performance Summary

- **YOLOv11s (112 test images, 1,788 objects @ 1024px):** `80.9%` mAP@50, `43.4%` mAP@50–95, `72.6%` Precision, `75.1%` Recall
- **MobileNetV2 CNN (1,788 test crops @ 224px, calibrated):** `93.8%` Plant vs. Weed accuracy (`91.0%` Weed Recall), `91.0%` 6-class accuracy (`77.3%` Macro F1)

## Deploy to Hugging Face Spaces (Docker, Free 16 GB RAM)

1. Create a new Space at `https://huggingface.co/spaces` using **Docker (Blank)** and **CPU basic (16 GB RAM, Free)**.
2. In this folder, initialize Git + Git LFS (for `.pt` and `.keras` weights) and push to your Space:
   ```powershell
   git init
   git lfs install
   git add .
   git commit -m "Deploy AgriVision WeedAI to Hugging Face Spaces"
   git remote add space https://huggingface.co/spaces/<YOUR_USERNAME>/<YOUR_SPACE_NAME>
   git push -u space main
   ```
   *(When prompted for a password by Git, paste a Hugging Face **Write** Access Token from Settings -> Access Tokens.)*
3. Wait for the **Building** status on your Space page to turn **Running**. Port `7860` serves both the React UI and `/api/*` endpoints.

## Local Development

### 1. FastAPI Backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2. React Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` and `/static/*` to `http://127.0.0.1:8000`.
