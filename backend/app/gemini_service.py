import os
import logging
from typing import List, Dict, Any, Optional, Tuple
from openai import OpenAI

logger = logging.getLogger(__name__)


def _format_roi_brief(rois: Optional[List[Dict[str, Any]]]) -> str:
    if not rois:
        return "None"
    parts = []
    for roi in rois[:4]:
        parts.append(f"{roi['id']} ({roi['region']}, score {roi['score']:.2f}, {roi['area_cm2']:.1f} cm2)")
    return "; ".join(parts)


def _fallback_summary(
    tb_probability: float,
    tier: str,
    primary_region: str,
    rois: Optional[List[Dict[str, Any]]] = None,
) -> str:
    rois = rois or []
    if tier == "NORMAL":
        return (
            "U-Net lung segmentation isolated clear bilateral lung fields (Green). "
            "Extrapulmonary Grad-CAM activations outside the lung mask outline were suppressed. "
            "No intrapulmonary TB or borderline ROI detected; routine clinical review advised."
        )

    color_name = "Red" if tb_probability > 0.75 else "Yellow"
    if not rois:
        if tb_probability > 0.75:
            return (
                f"DenseNet-121 screening indicates high TB probability ({tb_probability * 100:.1f}%, {tier}) "
                f"within {primary_region} ({color_name} U-Net mask). "
                "Urgent clinical review and sputum testing (CBNAAT/GeneXpert) advised."
            )
        return (
            f"DenseNet-121 screening indicates borderline findings ({tb_probability * 100:.1f}%, {tier}) "
            f"within {primary_region} ({color_name} U-Net mask). "
            "Clinical examination and microbiological correlation recommended."
        )

    r1 = rois[0]
    if len(rois) >= 2:
        r2 = rois[1]
        roi_desc = (
            f"in {r1['id']} ({r1['region']}, {color_name}, {r1['score']:.2f}) "
            f"and secondary focus in {r2['id']} ({r2['region']}, {color_name}, {r2['score']:.2f})"
        )
    else:
        roi_desc = f"in {r1['id']} ({r1['region']}, {color_name}, {r1['score']:.2f})"

    if tb_probability > 0.75:
        return (
            f"U-Net lung segmentation isolated bilateral lung fields. "
            f"Grad-CAM localized high-activation TB opacity {roi_desc}. "
            f"Urgent clinical review and sputum testing (CBNAAT/GeneXpert) advised."
        )

    return (
        f"U-Net lung segmentation isolated bilateral lung fields. "
        f"Grad-CAM localized moderate borderline opacity {roi_desc}. "
        f"Clinical examination and microbiological correlation recommended."
    )


def _call_openai_compatible(
    api_key: str,
    base_url: str,
    model: str,
    prompt: str,
) -> str:
    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=30,
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert AI radiology assistant in a tuberculosis CAD screening workstation. "
                    "Be concise, objective, and clinically precise."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.25,
    )
    return (response.choices[0].message.content or "").strip()


def generate_clinical_summary(
    tb_probability: float,
    tier: str,
    primary_region: str,
    rois: Optional[List[Dict[str, Any]]] = None,
    override_grok_key: Optional[str] = None,
) -> Tuple[str, str]:
    """Generate a clinical summary using Grok (preferred), Gemini (secondary), or deterministic fallback.

    Returns (summary_text, provider_name).
    """
    roi_summary = _format_roi_brief(rois)
    prompt = (
        f"Chest X-ray CAD results:\n"
        f"- TB probability: {tb_probability * 100:.1f}%\n"
        f"- ICMR triage tier: {tier}\n"
        f"- Primary anatomical region: {primary_region}\n"
        f"- Intrapulmonary Grad-CAM ROIs (masked to U-Net lung fields): {roi_summary}\n\n"
        "Write a concise clinical summary (strictly 2-3 sentences) mentioning the U-Net lung segmentation, "
        "primary region / localized ROIs (if any), and the recommended next clinical step for a pulmonologist."
    )

    grok_key = (override_grok_key or os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY") or "").strip()
    if grok_key:
        if grok_key.startswith("gsk_"):
            grok_base_url = os.getenv("GROK_BASE_URL", "").strip() or "https://api.groq.com/openai/v1"
            if grok_base_url == "https://api.x.ai/v1":
                grok_base_url = "https://api.groq.com/openai/v1"
            grok_model = os.getenv("GROK_MODEL", "").strip()
            if not grok_model or grok_model.startswith("grok"):
                grok_model = "llama-3.3-70b-versatile"
        else:
            grok_base_url = os.getenv("GROK_BASE_URL", "https://api.x.ai/v1").strip() or "https://api.x.ai/v1"
            grok_model = os.getenv("GROK_MODEL", "grok-3-mini").strip() or "grok-3-mini"

        try:
            text = _call_openai_compatible(grok_key, grok_base_url, grok_model, prompt)
            if text:
                return text, "grok"
        except Exception:
            logger.exception("Grok summary failed, checking secondary provider/fallback")

    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if gemini_key:
        gemini_model = (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip()
        try:
            text = _call_openai_compatible(
                gemini_key,
                "https://generativelanguage.googleapis.com/v1beta/openai/",
                gemini_model,
                prompt,
            )
            if text:
                return text, "gemini"
        except Exception:
            logger.exception("Gemini summary failed, using clinical fallback")

    return _fallback_summary(tb_probability, tier, primary_region, rois), "clinical_fallback"
