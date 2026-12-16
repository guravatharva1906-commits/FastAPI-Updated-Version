import os
import uuid
import base64
from collections import OrderedDict
from typing import Dict, Any, List, Tuple, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchxrayvision as xrv
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from tensorflow.keras import layers, Model
from tensorflow.keras.applications.resnet50 import preprocess_input

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
DIM = 384                  # U-Net resolution size
IMG_SIZE = 224             # DenseNet-121 input size
THRESHOLD = 0.25           # 25% sensitivity threshold for ICMR triage
DEFAULT_CAM_TAU = 0.40     # Default Grad-CAM ROI activation threshold
DEFAULT_OPACITY = 0.75     # Default overlay opacity
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# Small in-memory cache so interactive UI opacity/threshold/mode controls
# can re-render from the exact U-Net mask & Grad-CAM without re-running models.
_SCAN_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_MAX_CACHE_ITEMS = 12


# ---------------------------------------------------------------------------
# 1. U-Net Segmentation Architecture (TensorFlow / Keras)
# ---------------------------------------------------------------------------
def conv_block(x, f):
    for _ in range(2):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    return x


def build_unet():
    inp = layers.Input((DIM, DIM, 3))
    enc = tf.keras.applications.ResNet50(include_top=False, weights=None, input_tensor=inp)
    skips = [
        enc.get_layer(n).output
        for n in ("conv4_block6_out", "conv3_block4_out", "conv2_block3_out", "conv1_relu")
    ]
    x = enc.get_layer("conv5_block3_out").output
    for skip, f in zip(skips, (256, 128, 64, 32)):
        x = layers.UpSampling2D(2, interpolation="bilinear")(x)
        x = conv_block(layers.Concatenate()([x, skip]), f)
    x = layers.UpSampling2D(2, interpolation="bilinear")(x)
    x = conv_block(x, 16)
    return Model(inp, layers.Conv2D(1, 1, activation="sigmoid")(x))


# ---------------------------------------------------------------------------
# 2. TB Classifier Architecture (TorchXRayVision DenseNet-121)
# ---------------------------------------------------------------------------
class TBNet(nn.Module):
    def __init__(self, drop=0.4):
        super().__init__()
        base = xrv.models.DenseNet(weights="densenet121-res224-all")
        base.op_threshs = None
        self.features = base.features
        self.head = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(2048, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(drop / 2),
            nn.Linear(256, 1),
        )

    def encode(self, x):
        return F.relu(self.features(x))

    @staticmethod
    def pool(f, m):
        f = f.float()
        w = F.adaptive_avg_pool2d(m.float(), f.shape[-2:]).clamp(0, 1)
        avg = (f * w).sum((2, 3)) / (w.sum((2, 3)) + 1e-6)
        mx = (f * (w > 0.2).float()).amax((2, 3))
        return torch.cat([avg, mx], 1)

    def forward(self, x, m):
        return self.head(self.pool(self.encode(x), m)).squeeze(1)


# ---------------------------------------------------------------------------
# Model Loader Helper
# ---------------------------------------------------------------------------
def load_all_models(models_dir="models"):
    unet_weights_path = os.path.join(models_dir, "lung_unet_resnet50.weights.h5")
    tb_checkpoint_path = os.path.join(models_dir, "tb_densenet_checkpoint.pth")
    print("Loading U-Net segmentation model...")
    unet_model = build_unet()
    if os.path.exists(unet_weights_path):
        unet_model.load_weights(unet_weights_path)
        print("U-Net weights loaded successfully!")
    else:
        raise FileNotFoundError(f"U-Net weights not found at '{unet_weights_path}'")

    print("Loading fine-tuned DenseNet-121 TB classifier...")
    classifier_model = TBNet().to(DEVICE)
    if os.path.exists(tb_checkpoint_path):
        checkpoint = torch.load(tb_checkpoint_path, map_location=DEVICE)
        state_dict = checkpoint.get("state_dict", checkpoint)
        classifier_model.load_state_dict(state_dict)
        classifier_model.eval()
        print(f"TB Classifier weights loaded successfully! (Threshold: {THRESHOLD})")
    else:
        raise FileNotFoundError(f"PyTorch checkpoint not found at '{tb_checkpoint_path}'")
    return unet_model, classifier_model


# ---------------------------------------------------------------------------
# 3. Preprocessing & Segmentation Pipeline
# ---------------------------------------------------------------------------
def preprocess_unet(gray):
    g = cv2.resize(gray, (DIM, DIM), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(g, (1, 99))
    g = np.clip((g - lo) / (hi - lo + 1e-6), 0, 1)
    return CLAHE.apply((g * 255).astype(np.uint8))


def to_unet_input(x_uint8):
    x = np.stack([x_uint8] * 3, axis=-1).astype(np.float32)
    return preprocess_input(x)


def segment_and_prep_lung(image_bytes: bytes, unet_model):
    nparr = np.frombuffer(image_bytes, np.uint8)
    gray = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Could not decode image input. Upload a valid PNG, JPG, BMP, or TIFF radiograph.")

    orig_h, orig_w = gray.shape

    # 1. Predict U-Net Mask with test-time horizontal flip averaging
    x = preprocess_unet(gray)
    p = unet_model.predict(to_unet_input(np.stack([x, x[:, ::-1]])), verbose=0)[..., 0]
    prob = (p[0] + p[1][:, ::-1]) / 2.0
    prob_resized = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # 2. Postprocess exact U-Net mask (keep top 2 lung fields >= 15% of largest)
    m = (prob_resized > 0.5).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    if n > 1:
        areas = st[1:, cv2.CC_STAT_AREA]
        order = np.argsort(areas)[::-1]
        for k in order[:2]:
            if areas[k] >= 0.15 * areas[order[0]]:
                keep[lab == k + 1] = 1

    cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_out = np.zeros_like(keep)
    cv2.drawContours(mask_out, cnts, -1, 1, thickness=-1)

    nparr_color = np.frombuffer(image_bytes, np.uint8)
    color_img = cv2.imdecode(nparr_color, cv2.IMREAD_COLOR)
    if color_img is None:
        color_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    segmented_bgr = color_img * np.stack([mask_out] * 3, axis=-1)
    seg_gray = cv2.cvtColor(segmented_bgr, cv2.COLOR_BGR2GRAY)

    # 3. Crop to lung bounding box & square-pad to IMG_SIZE (224x224)
    ys, xs = np.where(mask_out > 0)
    if len(ys) < 100:
        y0, y1, x0, x1 = 0, orig_h, 0, orig_w
        lung_mask_box = np.ones_like(seg_gray)
    else:
        pad = int(0.03 * max(orig_h, orig_w))
        y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, orig_h)
        x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, orig_w)
        lung_mask_box = mask_out[y0:y1, x0:x1]

    g_crop = seg_gray[y0:y1, x0:x1]
    s = max(g_crop.shape[0], g_crop.shape[1])
    G = np.zeros((s, s), np.uint8)
    M = np.zeros((s, s), np.uint8)
    oy, ox = (s - g_crop.shape[0]) // 2, (s - g_crop.shape[1]) // 2
    G[oy:oy + g_crop.shape[0], ox:ox + g_crop.shape[1]] = g_crop
    M[oy:oy + g_crop.shape[0], ox:ox + g_crop.shape[1]] = lung_mask_box

    G = cv2.resize(G, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    M = cv2.resize(M, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    px = G[M > 0]
    if px.size > 0:
        lo, hi = np.percentile(px, (1, 99))
        G = np.clip((G.astype(np.float32) - lo) / (hi - lo + 1e-6), 0, 1) * 255
    G = (G * M).astype(np.uint8)

    tensor_x = (2.0 * (G.astype(np.float32) / 255.0) - 1.0) * 1024.0
    tensor_m = M.astype(np.float32)
    tensor_x_t = torch.from_numpy(tensor_x)[None, None].to(DEVICE)
    tensor_m_t = torch.from_numpy(tensor_m)[None, None].to(DEVICE)

    return (
        cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB),
        tensor_x_t,
        tensor_m_t,
        (y0, y1, x0, x1, orig_h, orig_w, oy, ox, s),
        mask_out,
        prob_resized,
    )


# ---------------------------------------------------------------------------
# 4. ICMR 3-Tier Triage & Color Theme Logic
# ---------------------------------------------------------------------------
def classify_icmr_tier(prob: float) -> Tuple[str, str]:
    if prob < THRESHOLD:
        return "NORMAL", "Low Risk: No active pulmonary tuberculosis indicators detected."
    elif prob <= 0.75:
        return "EXAMINATION REQUIRED", "Intermediate Risk / Borderline: Potential non-TB opacities requiring clinical correlation."
    else:
        return "TB SUSPECT (ACTIVE)", "High Risk: Radiographic findings highly consistent with active Pulmonary Tuberculosis."


def get_tier_metadata(tb_prob: float) -> Dict[str, Any]:
    tier, recommendation = classify_icmr_tier(tb_prob)
    if tb_prob > 0.75:
        return {
            "tier": tier,
            "tier_key": "tb_positive",
            "classification_finding": "TB Positive — High Risk",
            "recommendation": recommendation,
            "roi_prefix": "TB",
            # BGR colors for OpenCV
            "outline_bgr": (68, 68, 245),       # Red
            "fill_bgr": (45, 45, 220),          # Red fill
            "core_bgr": (70, 70, 255),          # Bright red core
            "mask_fill_bgr": (45, 45, 165),     # Subtle red lung tint
            "badge_text_bgr": (120, 120, 255),
            "header_bgr": (95, 95, 255),
        }
    elif tb_prob >= THRESHOLD:
        return {
            "tier": tier,
            "tier_key": "examination_required",
            "classification_finding": "Examination Required — Borderline",
            "recommendation": recommendation,
            "roi_prefix": "EXAM",
            "outline_bgr": (20, 210, 250),      # Yellow
            "fill_bgr": (25, 180, 240),         # Yellow-amber fill
            "core_bgr": (55, 225, 255),         # Bright yellow core
            "mask_fill_bgr": (20, 145, 175),    # Subtle yellow lung tint
            "badge_text_bgr": (70, 225, 255),
            "header_bgr": (60, 215, 250),
        }
    else:
        return {
            "tier": tier,
            "tier_key": "normal",
            "classification_finding": "Normal — No TB Findings",
            "recommendation": recommendation,
            "roi_prefix": "NORMAL",
            "outline_bgr": (115, 220, 75),      # Green
            "fill_bgr": (95, 185, 65),
            "core_bgr": (130, 235, 95),
            "mask_fill_bgr": (85, 165, 60),     # Green lung field fill
            "badge_text_bgr": (140, 235, 110),
            "header_bgr": (120, 225, 95),
        }


# ---------------------------------------------------------------------------
# 5. Anatomical Region Mapping & ROI Extraction
# ---------------------------------------------------------------------------
def _compute_lung_anatomy_bounds(mask_out: np.ndarray) -> Dict[str, Any]:
    h, w = mask_out.shape
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_out, connectivity=8)

    components = []
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area > 50:
            components.append({
                "area": area,
                "cx": float(centroids[idx][0]),
                "cy": float(centroids[idx][1]),
                "x0": int(stats[idx, cv2.CC_STAT_LEFT]),
                "y0": int(stats[idx, cv2.CC_STAT_TOP]),
                "w": int(stats[idx, cv2.CC_STAT_WIDTH]),
                "h": int(stats[idx, cv2.CC_STAT_HEIGHT]),
            })

    components.sort(key=lambda c: c["area"], reverse=True)
    if len(components) >= 2:
        c_pair = sorted(components[:2], key=lambda c: c["cx"])
        right_lung, left_lung = c_pair[0], c_pair[1]  # PA radiograph: viewer-left = Right lung
        mid_x = (right_lung["cx"] + left_lung["cx"]) / 2.0
    elif len(components) == 1:
        comp = components[0]
        mid_x = w / 2.0
        if comp["cx"] < mid_x:
            right_lung, left_lung = comp, {"y0": comp["y0"], "h": comp["h"]}
        else:
            right_lung, left_lung = {"y0": comp["y0"], "h": comp["h"]}, comp
    else:
        mid_x = w / 2.0
        right_lung = {"y0": int(h * 0.12), "h": int(h * 0.72)}
        left_lung = {"y0": int(h * 0.12), "h": int(h * 0.72)}

    ys, xs = np.where(mask_out > 0)
    lung_bbox_w = int(xs.max() - xs.min()) if len(xs) > 0 else int(w * 0.65)
    px_per_cm = max(lung_bbox_w / 28.0, 1.0)  # Approximate PA chest lung span ~28 cm

    return {
        "mid_x": mid_x,
        "right_lung": right_lung,
        "left_lung": left_lung,
        "px_per_cm": px_per_cm,
        "lung_area_px": int(mask_out.sum()),
    }


def _describe_anatomical_zone(
    cx: float,
    cy: float,
    anatomy: Dict[str, Any],
    tier_key: str,
) -> Tuple[str, str]:
    if cx < anatomy["mid_x"]:
        side = "Right"
        lung_box = anatomy["right_lung"]
    else:
        side = "Left"
        lung_box = anatomy["left_lung"]

    rel_y = (cy - lung_box["y0"]) / max(float(lung_box["h"]), 1.0)
    rel_y = float(np.clip(rel_y, 0.0, 1.0))

    if rel_y < 0.22:
        zone = f"{side} Apical Zone"
        desc = "Apical-posterior infiltrate" if tier_key == "tb_positive" else "Apical pleural thickening"
    elif rel_y < 0.42:
        zone = f"{side} Upper Lobe"
        desc = "Apical-posterior consolidation" if tier_key == "tb_positive" else "Upper zone borderline opacity"
    elif rel_y < 0.58:
        zone = f"{side} Mid-Upper Zone"
        desc = "Focal nodular infiltrate" if tier_key == "tb_positive" else "Mid-upper parenchymal haze"
    elif rel_y < 0.78:
        zone = f"{side} Mid-Lower Zone"
        desc = "Lower-mid airspace consolidation" if tier_key == "tb_positive" else "Mid-lower parenchymal haze"
    else:
        zone = f"{side} Lower Zone"
        desc = "Basal parenchymal infiltrate" if tier_key == "tb_positive" else "Basal subtle opacity"

    return zone, desc


def extract_intrapulmonary_rois(
    cam_smooth: np.ndarray,
    mask_out: np.ndarray,
    tb_prob: float,
    tau: float = DEFAULT_CAM_TAU,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray]]:
    """Extract thresholded Grad-CAM contours strictly inside the U-Net lung mask."""
    meta = get_tier_metadata(tb_prob)
    if meta["tier_key"] == "normal":
        return [], []

    h, w = cam_smooth.shape
    anatomy = _compute_lung_anatomy_bounds(mask_out)
    lung_area = max(anatomy["lung_area_px"], 1)
    min_area = max(int(lung_area * 0.004), int(h * w * 0.0008))

    valid_contours = []
    used_tau = float(tau)
    for try_tau in (tau, min(tau, 0.30), min(tau, 0.20), min(tau, 0.10)):
        binary = ((cam_smooth >= try_tau) & (mask_out > 0)).astype(np.uint8)
        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered = [c for c in cnts if cv2.contourArea(c) >= min_area]
        if filtered:
            valid_contours = filtered
            used_tau = try_tau
            break

    if not valid_contours:
        return [], []

    # Sort by peak activation * sqrt(area) so strongest clinical focus becomes R1
    scored_contours = []
    for cnt in valid_contours:
        cnt_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cnt_mask, [cnt], -1, 1, thickness=-1)
        vals = cam_smooth[cnt_mask > 0]
        peak_cam = float(vals.max()) if vals.size > 0 else 0.0
        mean_cam = float(vals.mean()) if vals.size > 0 else 0.0
        area_px = float(cv2.contourArea(cnt))
        priority = peak_cam * (area_px ** 0.25)
        scored_contours.append((priority, peak_cam, mean_cam, area_px, cnt))

    scored_contours.sort(key=lambda item: item[0], reverse=True)
    scored_contours = scored_contours[:4]

    rois: List[Dict[str, Any]] = []
    roi_contours: List[np.ndarray] = []

    for idx, (_, peak_cam, mean_cam, area_px, cnt) in enumerate(scored_contours, start=1):
        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
        else:
            x, y, bw, bh = cv2.boundingRect(cnt)
            cx, cy = x + bw / 2.0, y + bh / 2.0

        zone, desc = _describe_anatomical_zone(cx, cy, anatomy, meta["tier_key"])
        # Ground ROI score in both the classifier probability and local Grad-CAM intensity
        local_strength = 0.65 * peak_cam + 0.35 * mean_cam
        roi_score = float(np.clip(tb_prob * (0.45 + 0.55 * local_strength), 0.10, 0.99))
        area_cm2 = round(area_px / (anatomy["px_per_cm"] ** 2), 1)
        x, y, bw, bh = cv2.boundingRect(cnt)

        rois.append({
            "id": f"R{idx}",
            "region": zone,
            "description": desc,
            "score": round(roi_score, 2),
            "area_cm2": max(area_cm2, 0.4),
            "area_ratio": round(area_px / lung_area, 4),
            "tau_used": round(used_tau, 2),
            "bbox": [int(x), int(y), int(bw), int(bh)],
            "centroid": [round(cx, 1), round(cy, 1)],
        })
        roi_contours.append(cnt)

    return rois, roi_contours


# ---------------------------------------------------------------------------
# 6. High-Precision Radiograph + U-Net + Grad-CAM Renderer
# ---------------------------------------------------------------------------
def _draw_dashed_contours(
    img: np.ndarray,
    contours: List[np.ndarray],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 8,
    gap_len: int = 6,
):
    for cnt in contours:
        if len(cnt) < 3:
            continue
        pts = cnt.reshape(-1, 2)
        n_pts = len(pts)
        step_period = dash_len + gap_len
        accum = 0.0
        for i in range(n_pts):
            p1 = pts[i].astype(np.float32)
            p2 = pts[(i + 1) % n_pts].astype(np.float32)
            seg_vec = p2 - p1
            seg_len = float(np.linalg.norm(seg_vec))
            if seg_len < 1e-3:
                continue
            direction = seg_vec / seg_len
            pos = 0.0
            while pos < seg_len:
                mod = accum % step_period
                if mod < dash_len:
                    draw_rem = min(dash_len - mod, seg_len - pos)
                    a = tuple(np.round(p1 + direction * pos).astype(int))
                    b = tuple(np.round(p1 + direction * (pos + draw_rem)).astype(int))
                    cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
                    pos += draw_rem
                    accum += draw_rem
                else:
                    skip_rem = min(step_period - mod, seg_len - pos)
                    pos += skip_rem
                    accum += skip_rem


_FONT_CANDIDATES = (
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/seguisb.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
)


def _get_font(size: int) -> ImageFont.ImageFont:
    size = max(10, int(size))
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _bgr_to_rgb(color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (int(color[2]), int(color[1]), int(color[0]))


def _draw_pil_pill(
    pil_img: Image.Image,
    text: str,
    center_x: int,
    center_y: int,
    border_bgr: Tuple[int, int, int],
    text_bgr: Tuple[int, int, int],
    bg_rgb: Tuple[int, int, int] = (14, 18, 24),
    font_size: int = 13,
    pad_x: int = 9,
    pad_y: int = 5,
    alpha: float = 0.88,
    align_left: Optional[int] = None,
    align_right: Optional[int] = None,
):
    font = _get_font(font_size)
    tmp_draw = ImageDraw.Draw(pil_img)
    bbox = tmp_draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    w, h = pil_img.size

    box_w = tw + 2 * pad_x
    box_h = th + 2 * pad_y

    if align_left is not None:
        x1 = max(6, min(w - box_w - 6, align_left))
    elif align_right is not None:
        x1 = max(6, min(w - box_w - 6, align_right - box_w))
    else:
        x1 = max(6, min(w - box_w - 6, center_x - box_w // 2))
    y1 = max(6, min(h - box_h - 6, center_y - box_h // 2))
    x2 = x1 + box_w
    y2 = y1 + box_h

    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    radius = max(4, box_h // 4)
    odraw.rounded_rectangle(
        [x1, y1, x2, y2],
        radius=radius,
        fill=(*bg_rgb, int(255 * alpha)),
        outline=(*_bgr_to_rgb(border_bgr), 235),
        width=1,
    )
    odraw.text(
        (x1 + pad_x - bbox[0], y1 + pad_y - bbox[1]),
        text,
        font=font,
        fill=(*_bgr_to_rgb(text_bgr), 255),
    )
    composited = Image.alpha_composite(pil_img.convert("RGBA"), overlay)
    pil_img.paste(composited.convert("RGB"))


def _scale_for_display(orig_h: int, orig_w: int) -> Tuple[int, int]:
    """Normalize display canvas resolution for crisp typography across any input size."""
    max_side = max(orig_h, orig_w)
    if 640 <= max_side <= 960:
        return orig_h, orig_w
    target = 768.0
    scale = target / float(max_side)
    return max(320, int(round(orig_h * scale))), max(320, int(round(orig_w * scale)))


def _encode_png_b64(bgr_img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr_img)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    return f"data:image/png;base64,{base64.b64encode(buf).decode('utf-8')}"


def render_original_scan_card(enhanced_bgr: np.ndarray, orig_w: int, orig_h: int) -> str:
    disp_h, disp_w = _scale_for_display(orig_h, orig_w)
    interp = cv2.INTER_AREA if disp_w < orig_w else cv2.INTER_CUBIC
    scan = cv2.resize(enhanced_bgr, (disp_w, disp_h), interpolation=interp)

    scale = disp_w / 768.0
    header_h = max(36, int(round(46 * scale)))
    footer_h = max(30, int(round(38 * scale)))

    canvas = np.full((disp_h + header_h + footer_h, disp_w, 3), (10, 12, 16), dtype=np.uint8)
    canvas[header_h:header_h + disp_h, :] = scan

    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    f_hdr = _get_font(int(round(16 * scale)))
    f_sub = _get_font(int(round(14 * scale)))
    f_rl = _get_font(int(round(17 * scale)))

    hdr_y = int(round(header_h * 0.28))
    draw.text((int(18 * scale), hdr_y), "ORIGINAL SCAN", font=f_hdr, fill=(235, 240, 246))

    dim_txt = f"{orig_w} × {orig_h} · PA View"
    dim_box = draw.textbbox((0, 0), dim_txt, font=f_sub)
    dw = dim_box[2] - dim_box[0]
    draw.text((disp_w - dw - int(18 * scale), hdr_y + 1), dim_txt, font=f_sub, fill=(165, 175, 186))

    # R / L radiographic markers
    marker_y = header_h + int(14 * scale)
    draw.text((int(18 * scale), marker_y), "R", font=f_rl, fill=(245, 247, 250))
    l_box = draw.textbbox((0, 0), "L", font=f_rl)
    draw.text((disp_w - (l_box[2] - l_box[0]) - int(18 * scale), marker_y), "L", font=f_rl, fill=(245, 247, 250))

    out_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return _encode_png_b64(out_bgr)


def render_gradcam_card(
    enhanced_bgr: np.ndarray,
    mask_out: np.ndarray,
    cam_smooth: np.ndarray,
    tb_prob: float,
    mask_conf: float,
    rois: List[Dict[str, Any]],
    roi_contours: List[np.ndarray],
    orig_w: int,
    orig_h: int,
    mode: str = "heatmap",
    opacity: float = DEFAULT_OPACITY,
    tau: float = DEFAULT_CAM_TAU,
) -> str:
    """Render the Grad-CAM + U-Net ROI image in 'heatmap', 'contours', or 'thermal' mode."""
    disp_h, disp_w = _scale_for_display(orig_h, orig_w)
    scale = disp_w / 768.0
    meta = get_tier_metadata(tb_prob)

    interp_img = cv2.INTER_AREA if disp_w < orig_w else cv2.INTER_CUBIC
    base = cv2.resize(enhanced_bgr, (disp_w, disp_h), interpolation=interp_img)
    mask_disp = cv2.resize(mask_out, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
    cam_disp = cv2.resize(cam_smooth, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)

    lung_cnts, _ = cv2.findContours(mask_disp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_cnts_disp = []
    if roi_contours:
        sx = disp_w / float(orig_w)
        sy = disp_h / float(orig_h)
        for cnt in roi_contours:
            scaled = cnt.astype(np.float32).copy()
            scaled[..., 0] *= sx
            scaled[..., 1] *= sy
            roi_cnts_disp.append(np.round(scaled).astype(np.int32))

    work = base.copy()
    opacity = float(np.clip(opacity, 0.0, 1.0))

    # 1. Mode-specific overlays strictly inside the U-Net lung mask
    if mode == "thermal":
        cam_uint8 = np.uint8(np.clip(cam_disp, 0.0, 1.0) * 255)
        thermal_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        active_mask = ((mask_disp > 0) & (cam_disp >= max(0.10, tau * 0.5))).astype(np.float32)
        if meta["tier_key"] == "normal":
            active_mask = (mask_disp > 0).astype(np.float32) * 0.35
        alpha_map = (active_mask * opacity * 0.72)[..., None]
        work = np.uint8(np.clip(work * (1.0 - alpha_map) + thermal_bgr * alpha_map, 0, 255))
    else:
        if meta["tier_key"] == "normal":
            tint_alpha = (0.18 * opacity) if mode == "heatmap" else (0.06 * opacity)
        else:
            tint_alpha = (0.05 * opacity) if mode == "heatmap" else 0.0

        if tint_alpha > 0:
            tint_layer = work.copy()
            tint_layer[mask_disp > 0] = meta["mask_fill_bgr"]
            work = cv2.addWeighted(tint_layer, tint_alpha, work, 1.0 - tint_alpha, 0)

        if meta["tier_key"] != "normal" and roi_cnts_disp:
            if mode == "heatmap":
                fill_layer = work.copy()
                cv2.drawContours(fill_layer, roi_cnts_disp, -1, meta["fill_bgr"], thickness=-1)
                work = cv2.addWeighted(fill_layer, 0.44 * opacity, work, 1.0 - 0.44 * opacity, 0)

                core_bin = ((cam_disp >= max(tau + 0.18, 0.70)) & (mask_disp > 0)).astype(np.uint8)
                core_cnts, _ = cv2.findContours(core_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if core_cnts:
                    core_layer = work.copy()
                    cv2.drawContours(core_layer, core_cnts, -1, meta["core_bgr"], thickness=-1)
                    work = cv2.addWeighted(core_layer, 0.36 * opacity, work, 1.0 - 0.36 * opacity, 0)

            cv2.drawContours(
                work,
                roi_cnts_disp,
                -1,
                meta["outline_bgr"],
                thickness=max(2, int(round(2.5 * scale))),
                lineType=cv2.LINE_AA,
            )

    # 2. Exact U-Net lung segmentation dashed outline in tier color:
    #    Normal -> Green | Examination Required -> Yellow | TB Positive -> Red
    _draw_dashed_contours(
        work,
        lung_cnts,
        color=meta["outline_bgr"],
        thickness=max(2, int(round(2.0 * scale))),
        dash_len=max(6, int(round(8 * scale))),
        gap_len=max(4, int(round(5 * scale))),
    )

    # 3. Header + Footer framing bars
    header_h = max(36, int(round(46 * scale)))
    footer_h = max(34, int(round(42 * scale)))
    canvas = np.full((disp_h + header_h + footer_h, disp_w, 3), (10, 12, 16), dtype=np.uint8)
    canvas[header_h:header_h + disp_h, :] = work

    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    f_hdr = _get_font(int(round(16 * scale)))
    f_sub = _get_font(int(round(14 * scale)))
    f_rl = _get_font(int(round(17 * scale)))

    hdr_y = int(round(header_h * 0.28))
    draw.text(
        (int(18 * scale), hdr_y),
        "GRAD-CAM · U-NET ROI",
        font=f_hdr,
        fill=_bgr_to_rgb(meta["header_bgr"]),
    )
    model_txt = "DenseNet-121"
    m_box = draw.textbbox((0, 0), model_txt, font=f_sub)
    draw.text(
        (disp_w - (m_box[2] - m_box[0]) - int(18 * scale), hdr_y + 1),
        model_txt,
        font=f_sub,
        fill=(165, 175, 186),
    )

    # R / L radiographic markers inside scan area
    marker_y = header_h + int(14 * scale)
    draw.text((int(18 * scale), marker_y), "R", font=f_rl, fill=(245, 247, 250))
    l_box = draw.textbbox((0, 0), "L", font=f_rl)
    draw.text((disp_w - (l_box[2] - l_box[0]) - int(18 * scale), marker_y), "L", font=f_rl, fill=(245, 247, 250))

    # 4. ROI Pill Badges
    pill_fs = max(11, int(round(13 * scale)))
    if meta["tier_key"] == "normal":
        _draw_pil_pill(
            pil_img,
            "NORMAL • 0 ABNORMAL ROI",
            center_x=disp_w // 2,
            center_y=header_h + int(24 * scale),
            border_bgr=meta["outline_bgr"],
            text_bgr=meta["badge_text_bgr"],
            bg_rgb=(12, 34, 22),
            font_size=pill_fs,
            pad_x=max(8, int(10 * scale)),
            pad_y=max(4, int(5 * scale)),
        )
    else:
        sx = disp_w / float(orig_w)
        sy = disp_h / float(orig_h)
        for roi in rois:
            bx, by, bw, bh = roi["bbox"]
            cx_disp = int(round((bx + bw / 2.0) * sx))
            top_y_disp = header_h + int(round(by * sy))
            cy_badge = top_y_disp - int(16 * scale)
            if cy_badge < header_h + int(22 * scale):
                cy_badge = header_h + int(round((by + bh / 2.0) * sy))
            label = f"{roi['id']} • {meta['roi_prefix']} {roi['score']:.2f}"
            _draw_pil_pill(
                pil_img,
                label,
                center_x=cx_disp,
                center_y=cy_badge,
                border_bgr=meta["outline_bgr"],
                text_bgr=meta["badge_text_bgr"],
                bg_rgb=(14, 16, 22),
                font_size=pill_fs,
                pad_x=max(6, int(8 * scale)),
                pad_y=max(3, int(4 * scale)),
            )

    # 5. Footer Pills: U-Net Mask Conf & Threshold tau
    footer_cy = header_h + disp_h + footer_h // 2
    _draw_pil_pill(
        pil_img,
        f"U-Net Mask • Conf {mask_conf:.2f}",
        center_x=0,
        center_y=footer_cy,
        border_bgr=(70, 80, 92),
        text_bgr=(215, 225, 232),
        bg_rgb=(20, 24, 30),
        font_size=pill_fs,
        pad_x=max(7, int(9 * scale)),
        pad_y=max(3, int(4 * scale)),
        alpha=0.95,
        align_left=int(16 * scale),
    )

    _draw_pil_pill(
        pil_img,
        f"τ ≥ {tau:.2f}",
        center_x=0,
        center_y=footer_cy,
        border_bgr=meta["outline_bgr"],
        text_bgr=meta["badge_text_bgr"],
        bg_rgb=(20, 24, 30),
        font_size=pill_fs,
        pad_x=max(7, int(9 * scale)),
        pad_y=max(3, int(4 * scale)),
        alpha=0.95,
        align_right=disp_w - int(16 * scale),
    )

    out_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return _encode_png_b64(out_bgr)


# ---------------------------------------------------------------------------
# 7. Full Inference & Cached Re-Render Entrypoints
# ---------------------------------------------------------------------------
def _cache_scan_state(scan_id: str, state: Dict[str, Any]):
    _SCAN_CACHE[scan_id] = state
    _SCAN_CACHE.move_to_end(scan_id)
    while len(_SCAN_CACHE) > _MAX_CACHE_ITEMS:
        _SCAN_CACHE.popitem(last=False)


def rerender_cached_scan(
    scan_id: str,
    mode: str = "heatmap",
    opacity: float = DEFAULT_OPACITY,
    tau: float = DEFAULT_CAM_TAU,
) -> Dict[str, Any]:
    state = _SCAN_CACHE.get(scan_id)
    if state is None:
        raise KeyError(f"Scan '{scan_id}' not found in session cache.")

    rois, roi_contours = extract_intrapulmonary_rois(
        state["cam_smooth"],
        state["mask_out"],
        state["tb_prob"],
        tau=tau,
    )
    meta = get_tier_metadata(state["tb_prob"])
    primary_region = rois[0]["region"] if rois else "Bilateral Lung Fields"

    heatmap_b64 = render_gradcam_card(
        enhanced_bgr=state["enhanced_bgr"],
        mask_out=state["mask_out"],
        cam_smooth=state["cam_smooth"],
        tb_prob=state["tb_prob"],
        mask_conf=state["mask_conf"],
        rois=rois,
        roi_contours=roi_contours,
        orig_w=state["orig_w"],
        orig_h=state["orig_h"],
        mode=mode,
        opacity=opacity,
        tau=tau,
    )
    return {
        "scan_id": scan_id,
        "mode": mode,
        "opacity": opacity,
        "threshold": tau,
        "primary_region": primary_region,
        "tier_key": meta["tier_key"],
        "rois": rois,
        "heatmap_image": heatmap_b64,
    }


def run_inference_pipeline(
    unet_model,
    classifier_model,
    image_bytes: bytes,
    tau: float = DEFAULT_CAM_TAU,
    opacity: float = DEFAULT_OPACITY,
) -> Dict[str, Any]:
    (
        orig_rgb,
        tensor_x,
        tensor_m,
        box_coords,
        mask_out,
        prob_resized,
    ) = segment_and_prep_lung(image_bytes, unet_model)
    y0, y1, x0, x1, orig_h, orig_w, oy, ox, s = box_coords

    classifier_model.eval()
    classifier_model.zero_grad()

    with torch.set_grad_enabled(True):
        f = classifier_model.encode(tensor_x)
        f.retain_grad()
        logit = classifier_model.head(classifier_model.pool(f, tensor_m)).squeeze(1)
        tb_prob = float(torch.sigmoid(logit).item())
        logit.sum().backward()

    # Compute Grad-CAM at 224x224 and map accurately back to original image coordinates
    w_grad = f.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w_grad * f).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    cam = cam / (cam.max() + 1e-8)

    # Un-pad & un-crop back to (orig_h, orig_w)
    cam_sq = cv2.resize(cam, (s, s), interpolation=cv2.INTER_CUBIC)
    crop_h, crop_w = y1 - y0, x1 - x0
    cam_crop = cam_sq[oy:oy + crop_h, ox:ox + crop_w]
    cam_full = np.zeros((orig_h, orig_w), dtype=np.float32)
    cam_full[y0:y1, x0:x1] = cam_crop

    # Suppress extrapulmonary activations strictly outside the U-Net lung mask
    mask_f = mask_out.astype(np.float32)
    cam_lung = cam_full * mask_f
    blur_k = max(15, (min(orig_h, orig_w) // 28) | 1)
    cam_smooth = cv2.GaussianBlur(cam_lung, (blur_k, blur_k), 0) * mask_f
    cam_max = float(cam_smooth.max())
    if cam_max > 1e-8:
        cam_smooth = cam_smooth / cam_max

    # High-contrast CLAHE base radiograph
    gray_orig = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY)
    enhanced_gray = CLAHE.apply(gray_orig)
    enhanced_bgr = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)

    # U-Net segmentation confidence inside predicted lung fields
    mask_pixels = prob_resized[mask_out > 0]
    mask_conf = float(mask_pixels.mean()) if mask_pixels.size > 0 else 0.0
    lung_area_pct = round(float(mask_out.sum()) / float(orig_h * orig_w) * 100.0, 1)

    meta = get_tier_metadata(tb_prob)
    rois, roi_contours = extract_intrapulmonary_rois(cam_smooth, mask_out, tb_prob, tau=tau)
    primary_region = rois[0]["region"] if rois else "Bilateral Lung Fields"

    original_base64 = render_original_scan_card(enhanced_bgr, orig_w, orig_h)
    heatmap_base64 = render_gradcam_card(
        enhanced_bgr, mask_out, cam_smooth, tb_prob, mask_conf,
        rois, roi_contours, orig_w, orig_h,
        mode="heatmap", opacity=opacity, tau=tau,
    )
    contours_base64 = render_gradcam_card(
        enhanced_bgr, mask_out, cam_smooth, tb_prob, mask_conf,
        rois, roi_contours, orig_w, orig_h,
        mode="contours", opacity=opacity, tau=tau,
    )
    thermal_base64 = render_gradcam_card(
        enhanced_bgr, mask_out, cam_smooth, tb_prob, mask_conf,
        rois, roi_contours, orig_w, orig_h,
        mode="thermal", opacity=opacity, tau=tau,
    )

    scan_id = str(uuid.uuid4())
    _cache_scan_state(
        scan_id,
        {
            "enhanced_bgr": enhanced_bgr,
            "mask_out": mask_out,
            "cam_smooth": cam_smooth,
            "tb_prob": tb_prob,
            "mask_conf": mask_conf,
            "orig_w": orig_w,
            "orig_h": orig_h,
        },
    )

    display_conf_val = (1.0 - tb_prob) * 100.0 if meta["tier_key"] == "normal" else tb_prob * 100.0

    return {
        # Existing JSON fields (preserved for backward compatibility)
        "tb_probability": tb_prob,
        "confidence_score": f"{round(tb_prob * 100, 1)}%",
        "prediction": meta["tier"],
        "primary_region": primary_region,
        "original_image": original_base64,
        "heatmap_image": heatmap_base64,
        # Enhanced diagnostic & visualization fields
        "scan_id": scan_id,
        "tier_key": meta["tier_key"],
        "classification_finding": meta["classification_finding"],
        "display_confidence": f"{round(display_conf_val)}%",
        "recommendation": meta["recommendation"],
        "image_dimensions": f"{orig_w} x {orig_h}",
        "threshold": tau,
        "opacity": opacity,
        "unet_mask_stats": {
            "mask_confidence": round(mask_conf, 3),
            "lung_area_pct": lung_area_pct,
            "extrapulmonary_suppressed": True,
        },
        "rois": rois,
        "contours_only_image": contours_base64,
        "thermal_only_image": thermal_base64,
    }
