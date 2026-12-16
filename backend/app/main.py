import os
import logging
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from app.inference import load_all_models, run_inference_pipeline, rerender_cached_scan
from app.gemini_service import generate_clinical_summary

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("Grok API key loaded: %s", bool(os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY")))
logger.info("Gemini fallback key loaded: %s", bool(os.getenv("GEMINI_API_KEY")))

app = FastAPI(title="Tuberculosis Screening CAD API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

unet_model = None
classifier_model = None


class RenderRequest(BaseModel):
    scan_id: str
    mode: str = Field(default="heatmap", pattern="^(heatmap|contours|thermal)$")
    opacity: float = Field(default=0.75, ge=0.0, le=1.0)
    threshold: float = Field(default=0.40, ge=0.10, le=0.90)


@app.on_event("startup")
def startup_event():
    global unet_model, classifier_model
    try:
        models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
        unet_model, classifier_model = load_all_models(models_dir=models_dir)
        logger.info("Successfully initialized both U-Net and DenseNet-121 models on server startup.")
    except Exception as e:
        logger.error(f"Failed to load models on startup: {str(e)}")
        raise e


@app.get("/")
def read_root():
    return {
        "status": "Online",
        "service": "Tuberculosis Screening CAD Backend",
        "models_loaded": bool(unet_model and classifier_model),
        "grok_configured": bool(os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY")),
    }


@app.post("/predict")
async def predict_cxr(
    file: UploadFile = File(...),
    x_grok_api_key: Optional[str] = Header(default=None, alias="X-Grok-Api-Key"),
):
    if not unet_model or not classifier_model:
        raise HTTPException(status_code=500, detail="Models are not loaded on the server.")

    try:
        file_bytes = await file.read()

        # 1. Run U-Net segmentation + DenseNet-121 inference + masked Grad-CAM
        inference_result = run_inference_pipeline(unet_model, classifier_model, file_bytes)

        # 2. Generate clinical summary (Grok preferred, Gemini secondary, deterministic fallback)
        ai_summary, summary_provider = generate_clinical_summary(
            tb_probability=inference_result["tb_probability"],
            tier=inference_result["prediction"],
            primary_region=inference_result["primary_region"],
            rois=inference_result["rois"],
            override_grok_key=x_grok_api_key,
        )

        return {
            "status": "success",
            "filename": file.filename,
            **inference_result,
            "ai_summary": ai_summary,
            "ai_summary_provider": summary_provider,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/render")
async def render_heatmap_variant(req: RenderRequest):
    try:
        return {
            "status": "success",
            **rerender_cached_scan(
                scan_id=req.scan_id,
                mode=req.mode,
                opacity=req.opacity,
                tau=req.threshold,
            ),
        }
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Render error")
        raise HTTPException(status_code=500, detail=str(e))


_FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
if _FRONTEND_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
