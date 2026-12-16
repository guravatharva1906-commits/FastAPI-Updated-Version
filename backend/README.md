# Tuberculosis Screening CAD Backend

FastAPI inference backend for chest X-ray tuberculosis triage combining a **ResNet-50 U-Net** lung segmentation model, a fine-tuned **DenseNet-121 (`TBNet`)** classifier, **lung-masked Grad-CAM ROI visualization**, and **Grok AI** clinical summaries.

## Quick Start

1. Place weights inside `models/`:
   - `models/lung_unet_resnet50.weights.h5`
   - `models/tb_densenet_checkpoint.pth`
2. Create `.env` from `.env.example` and configure `GROK_API_KEY`.
3. Install dependencies and start the server:
   ```bash
   pip install -r requirements.txt
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

## Endpoints

- `GET /` — Health check (`models_loaded`, `grok_configured`)
- `POST /predict` — Upload chest X-ray (`file`) with optional `X-Grok-Api-Key` header
- `POST /render` — Dynamically re-render cached scan (`mode`, `opacity`, `threshold`)
- `GET /ui/` — Serves `../frontend/` workstation UI if present

## Docker

```bash
docker build -t tb-screening-backend .
docker run -p 8000:8000 --env-file .env tb-screening-backend
```
