# Tuberculosis Screening CAD Platform

AI-assisted chest radiograph (CXR) tuberculosis screening platform combining **ResNet-50 U-Net** lung field segmentation, **DenseNet-121 (`TBNet`)** pulmonary tuberculosis classification, **lung-masked Grad-CAM ROI localization**, **Grok AI** clinical summaries, and an interactive **Workstation UI**.

---

## Key Features

- **U-Net Lung Segmentation (`384×384`)**: Isolates left and right lung fields with test-time horizontal flip averaging and connected-component filtering, suppressing extrapulmonary Grad-CAM activations outside the lung mask.
- **DenseNet-121 TB Classification (`224×224`)**: TorchXRayVision backbone with lung-masked average/max pooling (`TBNet`) and 3-tier ICMR triage:
  - **Normal** (`tb_probability < 0.25`): **Green** dashed U-Net lung mask outline (`NORMAL • 0 ABNORMAL ROI`).
  - **Examination Required** (`0.25 ≤ tb_probability ≤ 0.75`): **Yellow** dashed U-Net lung mask outline and yellow intrapulmonary ROIs (`R1 • EXAM ...`).
  - **TB Suspect / Positive** (`tb_probability > 0.75`): **Red** dashed U-Net lung mask outline and red intrapulmonary ROIs (`R1 • TB ...`).
- **Anatomical Primary Region & ROI Breakdown**: Maps localized Grad-CAM contours (`R1`, `R2`, ...) to radiological lung zones (`Right Upper Lobe`, `Right Mid-Lower Zone`, `Left Apical Zone`, `Bilateral Lung Fields`, etc.) with estimated area (`cm²`) and ROI score.
- **Grok AI Clinical Summary**: Uses `GROK_API_KEY` (xAI `https://api.x.ai/v1` or auto-detected `gsk_` Groq endpoint) to generate concise pulmonologist summaries, with Gemini secondary fallback and deterministic clinical fallback.
- **Interactive Testing Frontend (`/ui/`)**: Drag-and-drop scan upload, `Heatmap + ROI` / `Contours Only` / `Thermal Only` modes, live `Opacity` and `Threshold τ` sliders, raw API JSON inspector, and local Workstation Queue.

---

## Project Structure

```text
tb-screening-platform/
├── .gitignore
├── docker-compose.yml          # Full-stack Docker setup (API + UI + models)
├── README.md
├── frontend/
│   ├── index.html              # CAD Workstation UI
│   ├── styles.css              # Clinical workstation theme
│   └── app.js                  # /predict, /render, ROI cards, queue & JSON modal
└── backend/
    ├── .env                    # Local API keys (git-ignored)
    ├── .env.example            # Environment variable template
    ├── .gitignore
    ├── .dockerignore
    ├── Dockerfile
    ├── requirements.txt
    ├── README.md
    ├── models/
    │   ├── .gitkeep
    │   ├── lung_unet_resnet50.weights.h5
    │   └── tb_densenet_checkpoint.pth
    ├── tests/
    │   └── test_pipeline.py    # Unit tests for U-Net/Grad-CAM tiers & summary
    └── app/
        ├── __init__.py
        ├── main.py             # FastAPI app, /predict, /render, /ui mount
        ├── inference.py        # U-Net + DenseNet-121 + Grad-CAM + ROI renderer
        └── gemini_service.py   # Grok / Gemini / clinical fallback summary service
```

---

## Setup & Running Locally

### 1. Prerequisites
- Python **3.11+**
- Trained model weights inside `backend/models/`:
  - `lung_unet_resnet50.weights.h5`
  - `tb_densenet_checkpoint.pth`

### 2. Install Dependencies
```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `backend/.env.example` to `backend/.env` and set your Grok API key:
```env
GROK_API_KEY=your_grok_api_key_here
GROK_MODEL=grok-3-mini
GROK_BASE_URL=https://api.x.ai/v1
GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.5-flash
```
> If using a `gsk_...` Groq key instead of an xAI `xai-...` key, the service automatically routes to `https://api.groq.com/openai/v1` unless `GROK_BASE_URL` is overridden.

### 4. Start the Backend & Workstation UI
From the repository root (`tb-screening-platform/`):
```powershell
.\backend\venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```
Open in your browser:
- **Workstation UI**: `http://127.0.0.1:8000/ui/`
- **Swagger API Docs**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/`

---

## API Reference

### `GET /`
Returns backend status, model initialization state, and Grok configuration state:
```json
{
  "status": "Online",
  "service": "Tuberculosis Screening CAD Backend",
  "models_loaded": true,
  "grok_configured": true
}
```

### `POST /predict`
Multipart form upload (`file`) with optional `X-Grok-Api-Key` header override.

Preserves all original keys while adding structured localization metadata:
```json
{
  "status": "success",
  "filename": "chest_xray.png",
  "tb_probability": 0.94,
  "confidence_score": "94.0%",
  "prediction": "TB SUSPECT (ACTIVE)",
  "primary_region": "Right Upper Lobe",
  "original_image": "data:image/png;base64,...",
  "heatmap_image": "data:image/png;base64,...",
  "ai_summary": "...",
  "ai_summary_provider": "grok",
  "scan_id": "...",
  "tier_key": "tb_positive",
  "classification_finding": "TB Positive — High Risk",
  "display_confidence": "94%",
  "recommendation": "High Risk: Radiographic findings highly consistent with active Pulmonary Tuberculosis.",
  "image_dimensions": "1024 x 1024",
  "threshold": 0.4,
  "opacity": 0.75,
  "unet_mask_stats": {
    "mask_confidence": 0.96,
    "lung_area_pct": 34.2,
    "extrapulmonary_suppressed": true
  },
  "rois": [
    {
      "id": "R1",
      "region": "Right Upper Lobe",
      "description": "Apical-posterior consolidation",
      "score": 0.91,
      "area_cm2": 8.4
    }
  ],
  "contours_only_image": "data:image/png;base64,...",
  "thermal_only_image": "data:image/png;base64,..."
}
```

### `POST /render`
Re-renders a cached scan overlay (`heatmap`, `contours`, or `thermal`) at custom `opacity` (`0.0–1.0`) and `threshold` (`0.10–0.90`):
```json
{
  "scan_id": "<uuid-from-predict>",
  "mode": "heatmap",
  "opacity": 0.75,
  "threshold": 0.40
}
```

---

## Docker Usage

### Option A: Docker Compose (Recommended — Backend + Workstation UI)
From the repository root:
```bash
docker compose up --build
```
Then open `http://127.0.0.1:8000/ui/`.

### Option B: Standalone Backend Container
Build and run from `backend/`:
```bash
cd backend
docker build -t tb-screening-backend .
docker run -d -p 8000:8000 --env-file .env --name tb-cad-api tb-screening-backend
```
To also serve the `frontend/` UI from the same container at `/ui/`, mount it at runtime:
```bash
docker run -d -p 8000:8000 --env-file .env \
  -v "$(pwd)/../frontend:/frontend:ro" \
  --name tb-cad-api tb-screening-backend
```
