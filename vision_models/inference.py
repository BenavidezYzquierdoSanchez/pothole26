"""Módulo de Visión Computacional: YOLO26-seg (.pt y .onnx via ONNX Runtime) + Calidad Fotométrica + Demo OpenCV."""
from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from rag_agent.schemas import VisualContextResult
from vision_models.model_registry import (
    discover_trained_models,
    get_default_model_path,
)

# Caché en memoria para evitar recargar los pesos .pt / sesiones .onnx en cada inferencia de Streamlit
_YOLO_MODEL_CACHE: Dict[str, Any] = {}
_ONNX_SESSION_CACHE: Dict[str, Dict[str, Any]] = {}


def _load_yolo_cached(weights_path: str) -> Any:
    resolved = str(Path(weights_path).resolve())
    if resolved not in _YOLO_MODEL_CACHE:
        from ultralytics import YOLO  # type: ignore

        _YOLO_MODEL_CACHE[resolved] = YOLO(resolved)
    return _YOLO_MODEL_CACHE[resolved]


def _load_onnx_cached(onnx_path: str) -> Dict[str, Any]:
    """Carga y cachea una sesión ONNX Runtime (con metadatos de entrada/salida) o respaldo OpenCV DNN."""
    p = Path(onnx_path).resolve()
    key = f"{p}:{p.stat().st_mtime_ns}:{p.stat().st_size}"
    if key in _ONNX_SESSION_CACHE:
        return _ONNX_SESSION_CACHE[key]

    try:
        import onnxruntime as ort  # type: ignore

        avail = ort.get_available_providers()
        providers = [pr for pr in ("CUDAExecutionProvider", "CPUExecutionProvider") if pr in avail] or ["CPUExecutionProvider"]
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(p), sess_options=sess_opts, providers=providers)
        in0 = sess.get_inputs()[0]
        in_shape = list(in0.shape)
        in_dtype = np.float16 if "float16" in str(in0.type).lower() else np.float32

        is_nchw = True
        fixed_h: Optional[int] = None
        fixed_w: Optional[int] = None
        if len(in_shape) == 4:
            if in_shape[1] == 3 and in_shape[3] != 3:
                is_nchw = True
                ih, iw = in_shape[2], in_shape[3]
            elif in_shape[3] == 3 and in_shape[1] != 3:
                is_nchw = False
                ih, iw = in_shape[1], in_shape[2]
            else:
                is_nchw = True
                ih, iw = in_shape[2], in_shape[3]
            if isinstance(ih, int) and isinstance(iw, int) and ih > 0 and iw > 0:
                fixed_h, fixed_w = int(ih), int(iw)

        entry = {
            "backend": "onnxruntime",
            "session": sess,
            "input_name": in0.name,
            "output_names": [o.name for o in sess.get_outputs()],
            "input_dtype": in_dtype,
            "is_nchw": is_nchw,
            "fixed_h": fixed_h,
            "fixed_w": fixed_w,
            "provider": sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider",
        }
        _ONNX_SESSION_CACHE[key] = entry
        return entry
    except ImportError:
        pass

    # Respaldo 2: OpenCV DNN (si onnxruntime no está instalado en el entorno)
    net = cv2.dnn.readNetFromONNX(str(p))
    entry = {
        "backend": "opencv_dnn",
        "net": net,
        "input_name": "images",
        "output_names": list(net.getUnconnectedOutLayersNames()),
        "input_dtype": np.float32,
        "is_nchw": True,
        "fixed_h": None,
        "fixed_w": None,
        "provider": "OpenCV-DNN-CPU",
    }
    _ONNX_SESSION_CACHE[key] = entry
    return entry


def compute_image_quality_metrics(img_bgr: np.ndarray) -> Tuple[float, float, bool, bool, Optional[str]]:
    """Calcula luminancia media (detección nocturna) y proporción de brillo especular (charcos/lluvia)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    s_channel = hsv[:, :, 1]

    mean_lum = float(np.mean(v_channel))
    h = img_bgr.shape[0]
    road_v = v_channel[int(h * 0.40):, :]
    road_s = s_channel[int(h * 0.40):, :]
    glare_mask = (road_v > 228) & (road_s < 42)
    glare_ratio = float(np.mean(glare_mask) * 100.0)

    is_low_light = mean_lum < 60.0
    is_high_glare = glare_ratio > 6.5

    alerts = []
    if is_low_light:
        alerts.append(
            f"ALERTA DOMINIO NOCTURNO (luminancia={mean_lum:.1f}/255): En el test nocturno disjunto (120 frames), "
            "YOLO26s-seg desciende de 0.775 a 0.183 mAP@0.5 (recall ~0.19–0.23). Alta probabilidad de falsos negativos."
        )
    if is_high_glare:
        alerts.append(
            f"ALERTA REFLEJO/LLUVIA (brillo especular en calzada={glare_ratio:.1f}%): Posible presencia de charcos, "
            "gotas en parabrisas o contraluz; verificar visualmente posibles falsos positivos."
        )

    return mean_lum, glare_ratio, is_low_light, is_high_glare, (" | ".join(alerts) if alerts else None)


def classify_visual_severity(area_rel_pct: float, detections_count: int) -> str:
    if detections_count == 0 or area_rel_pct <= 0.0:
        return "SIN_DETECCION"
    if area_rel_pct >= 3.2:
        return "ALTA"
    if area_rel_pct >= 1.1:
        return "MEDIA"
    return "BAJA"


def _box_iou(b1: List[int], b2: List[int]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
    a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return float(inter / union) if union > 0 else 0.0


def _fuse_ensemble_detections(
    per_model_dets: List[List[Dict[str, Any]]],
    total_px: float,
    iou_match_threshold: float = 0.45,
    min_votes: int = 2,
) -> List[Dict[str, Any]]:
    """Fusiona detecciones multi-semilla (exp-v3 + exp-s43 + exp-s44) mediante consenso por IoU."""
    n_models = len(per_model_dets)
    if n_models == 0:
        return []
    eff_min_votes = max(1, min(min_votes, n_models))

    flat: List[Tuple[int, Dict[str, Any]]] = []
    for m_idx, dets in enumerate(per_model_dets):
        for d in dets:
            flat.append((m_idx, d))
    flat.sort(key=lambda item: float(item[1].get("conf", 0.0)), reverse=True)

    clusters: List[Dict[str, Any]] = []
    for m_idx, det in flat:
        best_c = None
        best_iou = 0.0
        for cl in clusters:
            if m_idx in cl["model_indices"]:
                continue
            iou = _box_iou(det["bbox"], cl["rep_bbox"])
            if iou >= iou_match_threshold and iou > best_iou:
                best_iou = iou
                best_c = cl
        if best_c is not None:
            best_c["items"].append(det)
            best_c["model_indices"].add(m_idx)
        else:
            clusters.append({
                "rep_bbox": det["bbox"],
                "items": [det],
                "model_indices": {m_idx},
            })

    fused: List[Dict[str, Any]] = []
    for cl in clusters:
        votes = len(cl["model_indices"])
        if votes < eff_min_votes:
            continue
        items = cl["items"]
        weights = np.array([d["conf"] for d in items], dtype=np.float64)
        w_sum = float(np.sum(weights)) or 1.0
        boxes = np.array([d["bbox"] for d in items], dtype=np.float64)
        avg_box = np.round(np.sum(boxes * weights[:, None], axis=0) / w_sum).astype(int).tolist()

        best_item = max(items, key=lambda d: d["conf"])
        poly = best_item.get("polygon")
        area_px = int(best_item["area_px"])
        area_rel = round(area_px / total_px * 100.0, 2)
        fused_conf = round(float(np.mean(weights)), 3)

        fused.append({
            "bbox": avg_box,
            "conf": fused_conf,
            "area_px": area_px,
            "area_rel_pct": area_rel,
            "severidad": classify_visual_severity(area_rel, 1),
            "polygon": poly,
            "votos_ensamble": f"{votes}/{n_models}",
        })

    fused.sort(key=lambda d: d["conf"], reverse=True)
    return fused


def _draw_overlay(img_bgr: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    """Dibuja máscaras poligonales translúcidas y etiquetas estilo Baches Perú."""
    overlay = img_bgr.copy()
    output = img_bgr.copy()

    color_map = {
        "ALTA": (54, 54, 220),    # Rojo BGR
        "MEDIA": (20, 150, 235),  # Ámbar BGR
        "BAJA": (123, 124, 14),   # Teal BGR
    }

    for idx, det in enumerate(detections, start=1):
        sev = det.get("severidad", "MEDIA")
        color = color_map.get(sev, (123, 124, 14))
        poly = det.get("polygon")
        if poly is not None and len(poly) >= 3:
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(output, [pts], isClosed=True, color=color, thickness=2)
        x1, y1, x2, y2 = det["bbox"]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        vote_txt = f" | {det['votos_ensamble']}" if det.get("votos_ensamble") else ""
        label = f"#{idx} {sev} | conf {det['conf']:.2f} | {det['area_rel_pct']:.2f}%{vote_txt}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        ty = max(y1 - 8, th + 6)
        cv2.rectangle(output, (x1, ty - th - 6), (x1 + tw + 10, ty + 4), color, -1)
        cv2.putText(output, label, (x1 + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.38, output, 0.62, 0, output)
    return output


def _opencv_heuristic_segment(img_bgr: np.ndarray, conf_threshold: float = 0.28) -> List[Dict[str, Any]]:
    """Segmentador heurístico de respaldo cuando no está instalado Ultralytics/ONNX o se elige Modo Demo."""
    h, w = img_bgr.shape[:2]
    total_px = float(h * w)
    roi_y = int(h * 0.42)
    roi = img_bgr[roi_y:, :]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    bg = cv2.GaussianBlur(gray, (151, 151), 0)
    diff = cv2.subtract(bg, blur)
    _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: List[Dict[str, Any]] = []

    min_area = max(350.0, total_px * 0.0018)
    max_area = total_px * 0.25

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if y + roi_y > int(h * 0.94):
            continue
        aspect = bw / max(bh, 1)
        if aspect > 6.5 or aspect < 0.2:
            continue

        mask_local = np.zeros_like(gray)
        cv2.drawContours(mask_local, [cnt], -1, 255, -1)
        mean_contrast = float(cv2.mean(diff, mask=mask_local)[0])
        conf = float(np.clip(0.32 + (mean_contrast / 95.0), 0.30, 0.91))
        if conf < conf_threshold:
            continue

        area_rel = round(area / total_px * 100.0, 2)
        sev = classify_visual_severity(area_rel, 1)
        shifted_poly = [[int(pt[0][0]), int(pt[0][1] + roi_y)] for pt in cv2.approxPolyDP(cnt, 3.0, True)]

        detections.append({
            "bbox": [int(x), int(y + roi_y), int(x + bw), int(y + bh + roi_y)],
            "conf": round(conf, 3),
            "area_px": int(area),
            "area_rel_pct": area_rel,
            "severidad": sev,
            "polygon": shifted_poly,
        })
    return detections


def _letterbox_bgr(img_bgr: np.ndarray, target_h: int, target_w: int) -> Tuple[np.ndarray, float, float, float]:
    """Redimensiona preservando proporción con relleno gris (114, 114, 114) estilo Ultralytics."""
    orig_h, orig_w = img_bgr.shape[:2]
    scale = min(target_w / max(orig_w, 1), target_h / max(orig_h, 1))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = (target_w - new_w) / 2.0
    pad_h = (target_h - new_h) / 2.0
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))

    canvas = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    if canvas.shape[0] != target_h or canvas.shape[1] != target_w:
        canvas = cv2.resize(canvas, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, float(left), float(top)


def _decode_onnx_yolo_outputs(
    outputs: List[np.ndarray],
    orig_h: int,
    orig_w: int,
    in_h: int,
    in_w: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    conf_threshold: float,
    iou_threshold: float,
    model_name: str,
) -> List[Dict[str, Any]]:
    """Decodifica tensores ONNX de YOLO-seg / YOLO26-seg (end-to-end [1,N,38] o clásico [1,37,N]) y reconstruye polígonos."""
    det_out: Optional[np.ndarray] = None
    proto_out: Optional[np.ndarray] = None
    for arr in outputs:
        np_arr = np.asarray(arr, dtype=np.float32)
        if np_arr.ndim == 4 and proto_out is None:
            proto_out = np_arr[0]
        elif np_arr.ndim == 3 and det_out is None:
            det_out = np_arr[0]
        elif np_arr.ndim == 2 and det_out is None:
            det_out = np_arr

    if det_out is None or det_out.size == 0:
        return []

    total_px = float(max(1, orig_h * orig_w))
    d0, d1 = det_out.shape

    # Determinar si es salida end-to-end [N, 6(+32)] (e.g. [300, 38] o [300, 6]) vs clásico [4+C(+32), N] (e.g. [37, 8400])
    has_protos = proto_out is not None
    mask_dim = 0
    if has_protos and proto_out is not None:
        # Detectar layout prototipos: [32, Hm, Wm] (NCHW) o [Hm, Wm, 32] (NHWC)
        if proto_out.shape[0] <= 64 and proto_out.shape[1] > 32:
            mask_dim = int(proto_out.shape[0])
            protos_chw = proto_out
        else:
            mask_dim = int(proto_out.shape[2])
            protos_chw = np.transpose(proto_out, (2, 0, 1))
    else:
        protos_chw = None

    boxes_xyxy: List[List[float]] = []
    scores: List[float] = []
    mask_coeffs_list: List[Optional[np.ndarray]] = []

    is_end2end = (d0 >= d1 and d1 in (6, 6 + mask_dim)) or (d0 <= 1000 and d1 in (6, 38))
    if is_end2end:
        # Formato [N, 6 + mask_dim]: [x1, y1, x2, y2, score, cls, coeffs...]
        confs = det_out[:, 4]
        valid_mask = (confs >= conf_threshold) & (confs <= 1.05)
        rows = det_out[valid_mask]
        if rows.size == 0:
            return []
        coords = rows[:, :4].copy()
        if float(np.max(coords)) <= 1.5:
            coords[:, [0, 2]] *= in_w
            coords[:, [1, 3]] *= in_h
        for idx_r in range(rows.shape[0]):
            boxes_xyxy.append(coords[idx_r].tolist())
            scores.append(float(rows[idx_r, 4]))
            if mask_dim > 0 and rows.shape[1] >= 6 + mask_dim:
                mask_coeffs_list.append(rows[idx_r, 6 : 6 + mask_dim])
            else:
                mask_coeffs_list.append(None)
    else:
        # Formato clásico [C, N] -> transponer a [N, C] si d0 < d1
        preds = det_out.T if d0 < d1 else det_out  # [N, C]
        c_dim = preds.shape[1]
        eff_mask_dim = mask_dim if (mask_dim > 0 and c_dim > 4 + mask_dim) else 0
        num_classes = max(1, c_dim - 4 - eff_mask_dim)

        cls_scores = preds[:, 4 : 4 + num_classes]
        max_scores = np.max(cls_scores, axis=1)
        keep_idx = np.where(max_scores >= conf_threshold)[0]
        if keep_idx.size == 0:
            return []

        sub = preds[keep_idx]
        sub_scores = max_scores[keep_idx]
        cx = sub[:, 0].copy()
        cy = sub[:, 1].copy()
        bw = sub[:, 2].copy()
        bh = sub[:, 3].copy()
        if float(np.max(bw)) <= 1.5 and float(np.max(bh)) <= 1.5:
            cx *= in_w
            cy *= in_h
            bw *= in_w
            bh *= in_h
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        x2 = cx + bw / 2.0
        y2 = cy + bh / 2.0

        for idx_r in range(sub.shape[0]):
            boxes_xyxy.append([float(x1[idx_r]), float(y1[idx_r]), float(x2[idx_r]), float(y2[idx_r])])
            scores.append(float(sub_scores[idx_r]))
            if eff_mask_dim > 0:
                mask_coeffs_list.append(sub[idx_r, 4 + num_classes : 4 + num_classes + eff_mask_dim])
            else:
                mask_coeffs_list.append(None)

    if not boxes_xyxy:
        return []

    # NMS mediante OpenCV (también limpia duplicados leves en modelos end-to-end)
    xywh_nms = [[b[0], b[1], max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])] for b in boxes_xyxy]
    kept_indices_raw = cv2.dnn.NMSBoxes(xywh_nms, scores, float(conf_threshold), float(iou_threshold))
    if kept_indices_raw is None or len(kept_indices_raw) == 0:
        return []
    kept_indices = [int(i) for i in np.array(kept_indices_raw).reshape(-1)]

    dets: List[Dict[str, Any]] = []
    for k in kept_indices:
        bx1, by1, bx2, by2 = boxes_xyxy[k]
        conf = float(scores[k])

        ox1 = int(round(np.clip((bx1 - pad_x) / scale, 0, orig_w - 1)))
        oy1 = int(round(np.clip((by1 - pad_y) / scale, 0, orig_h - 1)))
        ox2 = int(round(np.clip((bx2 - pad_x) / scale, 0, orig_w)))
        oy2 = int(round(np.clip((by2 - pad_y) / scale, 0, orig_h)))
        if ox2 - ox1 < 2 or oy2 - oy1 < 2:
            continue

        poly_pts = None
        area = float((ox2 - ox1) * (oy2 - oy1))
        coeffs = mask_coeffs_list[k]

        if protos_chw is not None and coeffs is not None:
            hm, wm = int(protos_chw.shape[1]), int(protos_chw.shape[2])
            logits = np.tensordot(coeffs.astype(np.float32), protos_chw, axes=([0], [0]))  # [Hm, Wm]
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

            # Recortar en espacio de prototipos al bbox en coordenadas letterbox
            mx1 = max(0, int(np.floor(bx1 / in_w * wm)))
            my1 = max(0, int(np.floor(by1 / in_h * hm)))
            mx2 = min(wm, int(np.ceil(bx2 / in_w * wm)))
            my2 = min(hm, int(np.ceil(by2 / in_h * hm)))
            cropped_bin = np.zeros((hm, wm), dtype=np.uint8)
            if mx2 > mx1 and my2 > my1:
                cropped_bin[my1:my2, mx1:mx2] = (probs[my1:my2, mx1:mx2] >= 0.5).astype(np.uint8) * 255

            # Escalar a espacio letterbox, quitar padding y llevar a resolución original
            mask_in = cv2.resize(cropped_bin, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
            y0_crop = int(max(0, round(pad_y)))
            x0_crop = int(max(0, round(pad_x)))
            y1_crop = int(min(in_h, round(in_h - pad_y)))
            x1_crop = int(min(in_w, round(in_w - pad_x)))
            if y1_crop > y0_crop and x1_crop > x0_crop:
                unpadded = mask_in[y0_crop:y1_crop, x0_crop:x1_crop]
            else:
                unpadded = mask_in
            mask_orig = cv2.resize(unpadded, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            _, mask_bin = cv2.threshold(mask_orig, 127, 255, cv2.THRESH_BINARY)

            contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                c_area = float(cv2.contourArea(largest))
                if c_area >= 4.0:
                    approx = cv2.approxPolyDP(largest, 2.0, True)
                    if len(approx) >= 3:
                        poly_pts = [[int(pt[0][0]), int(pt[0][1])] for pt in approx]
                        area = c_area

        area_rel = round(area / total_px * 100.0, 2)
        dets.append({
            "bbox": [ox1, oy1, ox2, oy2],
            "conf": round(conf, 3),
            "area_px": int(round(area)),
            "area_rel_pct": area_rel,
            "severidad": classify_visual_severity(area_rel, 1),
            "polygon": poly_pts,
            "modelo": model_name,
        })

    dets.sort(key=lambda d: d["conf"], reverse=True)
    return dets


def _predict_single_onnx(
    img_bgr: np.ndarray,
    onnx_path: str,
    conf_threshold: float,
    imgsz: int,
    iou_threshold: float,
    total_px: float,
) -> Tuple[List[Dict[str, Any]], str]:
    """Ejecuta inferencia nativa con un modelo .onnx vía ONNX Runtime (o OpenCV DNN como respaldo)."""
    loaded = _load_onnx_cached(onnx_path)
    orig_h, orig_w = img_bgr.shape[:2]
    in_h = int(loaded["fixed_h"] or imgsz)
    in_w = int(loaded["fixed_w"] or imgsz)

    lb_bgr, scale, pad_x, pad_y = _letterbox_bgr(img_bgr, in_h, in_w)
    lb_rgb = cv2.cvtColor(lb_bgr, cv2.COLOR_BGR2RGB)
    arr = lb_rgb.astype(np.float32) / 255.0

    if loaded["backend"] == "onnxruntime":
        if loaded["is_nchw"]:
            arr = np.transpose(arr, (2, 0, 1))
        tensor = np.expand_dims(arr, axis=0).astype(loaded["input_dtype"])
        raw_outputs = loaded["session"].run(loaded["output_names"], {loaded["input_name"]: tensor})
        backend_label = f"ONNX Runtime ({Path(onnx_path).name} | {in_w}×{in_h})"
    else:
        blob = cv2.dnn.blobFromImage(lb_bgr, scalefactor=1.0 / 255.0, size=(in_w, in_h), swapRB=True, crop=False)
        loaded["net"].setInput(blob)
        raw_outputs = list(loaded["net"].forward(loaded["output_names"]))
        backend_label = f"OpenCV DNN ONNX ({Path(onnx_path).name} | {in_w}×{in_h})"

    dets = _decode_onnx_yolo_outputs(
        outputs=raw_outputs,
        orig_h=orig_h,
        orig_w=orig_w,
        in_h=in_h,
        in_w=in_w,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        model_name=Path(onnx_path).name,
    )
    return dets, backend_label


def _predict_single_yolo(
    img_bgr: np.ndarray,
    weights_path: str,
    conf_threshold: float,
    imgsz: int,
    iou_threshold: float,
    total_px: float,
) -> List[Dict[str, Any]]:
    model = _load_yolo_cached(weights_path)
    res = model.predict(
        img_bgr,
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=imgsz,
        verbose=False,
    )[0]

    dets: List[Dict[str, Any]] = []
    boxes = res.boxes
    masks = res.masks
    if boxes is not None and len(boxes) > 0:
        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy().astype(int).tolist()
            conf = float(boxes.conf[i].cpu().numpy())
            poly_pts = None
            if masks is not None and i < len(masks.xy):
                poly_np = masks.xy[i].astype(np.int32)
                if len(poly_np) >= 3:
                    area = float(cv2.contourArea(poly_np))
                    poly_pts = poly_np.tolist()
                else:
                    area = float((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
            else:
                area = float((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
            area_rel = round(area / total_px * 100.0, 2)
            dets.append({
                "bbox": xyxy,
                "conf": round(conf, 3),
                "area_px": int(area),
                "area_rel_pct": area_rel,
                "severidad": classify_visual_severity(area_rel, 1),
                "polygon": poly_pts,
                "modelo": Path(weights_path).name,
            })
    return dets


def _predict_single_model(
    img_bgr: np.ndarray,
    weights_path: str,
    conf_threshold: float,
    imgsz: int,
    iou_threshold: float,
    total_px: float,
) -> Tuple[List[Dict[str, Any]], str]:
    """Despacha inferencia según extensión: .onnx (ONNX Runtime / OpenCV DNN) o .pt (Ultralytics)."""
    if str(weights_path).lower().endswith(".onnx"):
        return _predict_single_onnx(
            img_bgr,
            weights_path,
            conf_threshold=conf_threshold,
            imgsz=imgsz,
            iou_threshold=iou_threshold,
            total_px=total_px,
        )
    dets = _predict_single_yolo(
        img_bgr,
        weights_path,
        conf_threshold=conf_threshold,
        imgsz=imgsz,
        iou_threshold=iou_threshold,
        total_px=total_px,
    )
    return dets, f"Ultralytics YOLO26s-seg ({Path(weights_path).name} | imgsz={imgsz})"


def run_pothole_inference(
    pil_image: Image.Image,
    weights_path: Optional[str] = None,
    conf_threshold: float = 0.28,
    weights_paths: Optional[List[str]] = None,
    ensemble_mode: bool = False,
    min_votes: int = 2,
    imgsz: int = 960,
    iou_threshold: float = 0.45,
    use_demo_mode: bool = False,
) -> Tuple[VisualContextResult, Image.Image]:
    """Ejecuta YOLO26-seg (.pt o .onnx) individual o ensamble multi-semilla; con fallback seguro a OpenCV."""
    t0 = time.perf_counter()
    img_rgb = np.array(pil_image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    total_px = float(h * w)

    mean_lum, glare_ratio, is_low_light, is_high_glare, env_alert = compute_image_quality_metrics(img_bgr)

    detections: List[Dict[str, Any]] = []
    model_used = "Modo Demo OpenCV"

    if use_demo_mode:
        detections = _opencv_heuristic_segment(img_bgr, conf_threshold=conf_threshold)
        model_used = "Modo Demo OpenCV (seleccionado manualmente)"
    else:
        target_paths: List[str] = []
        if ensemble_mode:
            if weights_paths:
                target_paths = [p for p in weights_paths if p and Path(p).is_file()]
            else:
                target_paths = [m["abs_path"] for m in discover_trained_models() if Path(m["abs_path"]).is_file()]
        else:
            resolved_single = weights_path or get_default_model_path()
            if resolved_single and Path(resolved_single).is_file():
                target_paths = [resolved_single]

        if target_paths:
            try:
                if ensemble_mode and len(target_paths) > 1:
                    per_model = [
                        _predict_single_model(
                            img_bgr,
                            w_path,
                            conf_threshold=conf_threshold,
                            imgsz=imgsz,
                            iou_threshold=iou_threshold,
                            total_px=total_px,
                        )[0]
                        for w_path in target_paths
                    ]
                    detections = _fuse_ensemble_detections(
                        per_model,
                        total_px=total_px,
                        iou_match_threshold=iou_threshold,
                        min_votes=min_votes,
                    )
                    names = ", ".join(Path(p).stem for p in target_paths)
                    model_used = f"Ensamble YOLO26-seg ({names} | imgsz={imgsz} | consenso>={min_votes}/{len(target_paths)})"
                else:
                    w_path = target_paths[0]
                    detections, model_used = _predict_single_model(
                        img_bgr,
                        w_path,
                        conf_threshold=conf_threshold,
                        imgsz=imgsz,
                        iou_threshold=iou_threshold,
                        total_px=total_px,
                    )
            except Exception as exc:
                names = ", ".join(Path(p).name for p in target_paths)
                model_used = f"Modo Demo OpenCV (fallback; pesos [{names}], detalle: {type(exc).__name__}: {str(exc)[:80]})"
                detections = _opencv_heuristic_segment(img_bgr, conf_threshold=conf_threshold)
        else:
            model_used = "Modo Demo OpenCV (sin pesos .pt/.onnx disponibles)"
            detections = _opencv_heuristic_segment(img_bgr, conf_threshold=conf_threshold)

    annotated_bgr = _draw_overlay(img_bgr, detections)
    annotated_pil = Image.fromarray(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB))

    total_area_px = sum(d["area_px"] for d in detections)
    total_area_rel = round(total_area_px / total_px * 100.0, 2)
    avg_conf = round(float(np.mean([d["conf"] for d in detections])), 3) if detections else 0.0
    overall_sev = classify_visual_severity(total_area_rel, len(detections))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    clean_dets = [{k: v for k, v in d.items() if k != "polygon"} for d in detections]

    result = VisualContextResult(
        width=w,
        height=h,
        mean_luminance=round(mean_lum, 1),
        glare_ratio_pct=round(glare_ratio, 2),
        is_low_light=is_low_light,
        is_high_glare=is_high_glare,
        environment_alert=env_alert,
        model_used=model_used,
        detections_count=len(detections),
        total_area_px=int(total_area_px),
        area_rel_pct=total_area_rel,
        estimated_severity=overall_sev,  # type: ignore[arg-type]
        avg_confidence=avg_conf,
        detections=clean_dets,
        latency_ms=elapsed_ms,
    )
    return result, annotated_pil


def generate_demo_road_image(scenario: str = "diurno") -> Image.Image:
    """Genera una escena sintética realista desde parabrisas para pruebas inmediatas en Streamlit."""
    w, h = 960, 540
    img = np.zeros((h, w, 3), dtype=np.uint8)

    if scenario == "noche":
        img[:220, :] = (22, 18, 16)
        img[220:, :] = (34, 34, 38)
        pts_beam = np.array([[220, 540], [430, 240], [530, 240], [740, 540]], np.int32)
        cv2.fillPoly(img, [pts_beam], (52, 54, 58))
        pothole = np.array([[410, 390], [490, 372], [555, 398], [528, 438], [435, 442]], np.int32)
        cv2.fillPoly(img, [pothole], (14, 14, 16))
    elif scenario == "lluvia":
        img[:215, :] = (165, 160, 155)
        img[215:, :] = (92, 95, 100)
        cv2.ellipse(img, (320, 370), (140, 38), 0, 0, 360, (242, 244, 246), -1)
        cv2.ellipse(img, (680, 410), (130, 34), 0, 0, 360, (238, 242, 245), -1)
        pothole = np.array([[420, 365], [530, 355], [575, 395], [530, 440], [415, 425]], np.int32)
        cv2.fillPoly(img, [pothole], (36, 36, 40))
    else:
        img[:210, :] = (225, 195, 160)
        cv2.fillPoly(img, [np.array([[0, 210], [180, 130], [380, 210]], np.int32)], (115, 135, 145))
        cv2.fillPoly(img, [np.array([[580, 210], [780, 140], [960, 210]], np.int32)], (110, 130, 140))
        img[210:, :] = (132, 134, 138)
        rng = np.random.default_rng(42)
        noise = rng.integers(-8, 9, size=img[210:, :].shape, dtype=np.int16)
        img[210:, :] = np.clip(img[210:, :].astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.line(img, (475, 220), (475, 540), (90, 200, 235), 4)
        cv2.line(img, (180, 540), (400, 220), (235, 235, 235), 3)
        cv2.line(img, (780, 540), (560, 220), (235, 235, 235), 3)
        p1 = np.array([[515, 355], [615, 342], [685, 382], [655, 445], [535, 435], [498, 395]], np.int32)
        p2 = np.array([[295, 395], [365, 385], [392, 418], [345, 438], [285, 422]], np.int32)
        cv2.fillPoly(img, [p1], (52, 50, 54))
        cv2.polylines(img, [p1], True, (82, 80, 84), 3)
        cv2.fillPoly(img, [p2], (58, 56, 60))

    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _encode_bgr_to_jpeg_bytes(img_bgr: np.ndarray, quality: int = 86) -> bytes:
    ok, encoded = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        return encoded.tobytes()
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def generate_demo_road_video(output_path: str, duration_s: float = 3.0, fps: int = 10) -> str:
    """Genera un video sintético MP4 desde parabrisas con baches en movimiento para pruebas inmediatas."""
    w, h = 640, 360
    total_frames = max(10, int(round(duration_s * fps)))
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    for fourcc_code in ("mp4v", "avc1"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
        cand = cv2.VideoWriter(str(out_p), fourcc, float(fps), (w, h))
        if cand.isOpened():
            writer = cand
            break
    if writer is None:
        raise RuntimeError("No se pudo inicializar VideoWriter de OpenCV para generar el video demo.")

    rng = np.random.default_rng(7)
    try:
        for f_idx in range(total_frames):
            t = f_idx / max(total_frames - 1, 1)
            img = np.zeros((h, w, 3), dtype=np.uint8)
            # Cielo y cerros
            img[:140, :] = (222, 192, 158)
            cv2.fillPoly(img, [np.array([[0, 140], [130, 88], [270, 140]], np.int32)], (118, 136, 146))
            cv2.fillPoly(img, [np.array([[390, 140], [520, 92], [640, 140]], np.int32)], (112, 130, 140))
            # Calzada asfaltada
            img[140:, :] = (130, 132, 136)
            noise = rng.integers(-6, 7, size=img[140:, :].shape, dtype=np.int16)
            img[140:, :] = np.clip(img[140:, :].astype(np.int16) + noise, 0, 255).astype(np.uint8)
            # Líneas viales
            cv2.line(img, (320, 145), (320, 360), (85, 200, 235), 3)
            cv2.line(img, (115, 360), (265, 145), (235, 235, 235), 2)
            cv2.line(img, (525, 360), (375, 145), (235, 235, 235), 2)

            # Bache acercándose en perspectiva
            cy = int(195 + t * 115)
            scale = 0.55 + t * 0.95
            rx = int(42 * scale)
            ry = int(20 * scale)
            cx = int(385 + t * 30)
            cv2.ellipse(img, (cx, cy), (rx, ry), -6, 0, 360, (46, 45, 49), -1)
            cv2.ellipse(img, (cx, cy), (rx, ry), -6, 0, 360, (78, 76, 82), 2)

            # Segundo bache en el segundo tercio del recorrido
            if t >= 0.25:
                t2 = (t - 0.25) / 0.75
                cy2 = int(185 + t2 * 125)
                sc2 = 0.45 + t2 * 0.85
                cv2.ellipse(img, (int(235 - t2 * 22), cy2), (int(34 * sc2), int(16 * sc2)), 8, 0, 360, (52, 50, 55), -1)

            writer.write(img)
    finally:
        writer.release()

    return str(out_p)


def run_video_pothole_inference(
    video_path: str,
    weights_path: Optional[str] = None,
    conf_threshold: float = 0.28,
    weights_paths: Optional[List[str]] = None,
    ensemble_mode: bool = False,
    min_votes: int = 2,
    imgsz: int = 640,
    iou_threshold: float = 0.45,
    use_demo_mode: bool = False,
    sample_every_n: int = 5,
    max_frames: int = 60,
    output_video_path: Optional[str] = None,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Analiza un video fotograma a fotograma (con muestreo), genera video anotado y extrae fotogramas clave."""
    t_total = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir el archivo de video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.1 or fps > 120.0:
        fps = 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    step = max(1, int(sample_every_n))
    limit = max(1, int(max_frames))

    writer = None
    out_video_str: Optional[str] = None
    out_codec = "none"
    out_fps = max(2.0, min(30.0, fps / step))

    timeline: List[Dict[str, Any]] = []
    candidate_keyframes: List[Dict[str, Any]] = []
    sev_counts = {"SIN_DETECCION": 0, "BAJA": 0, "MEDIA": 0, "ALTA": 0}
    total_detections = 0
    frames_with_potholes = 0
    low_light_frames = 0
    high_glare_frames = 0
    model_used_label = "Modo Demo OpenCV"

    frame_idx = 0
    analyzed_count = 0

    try:
        while analyzed_count < limit:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            if width == 0 or height == 0:
                height, width = frame_bgr.shape[:2]

            # Inicializar VideoWriter con el primer frame válido
            if output_video_path and writer is None:
                out_p = Path(output_video_path)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                for codec in ("mp4v", "avc1"):
                    fourcc = cv2.VideoWriter_fourcc(*codec)
                    cand = cv2.VideoWriter(str(out_p), fourcc, out_fps, (width, height))
                    if cand.isOpened():
                        writer = cand
                        out_video_str = str(out_p)
                        out_codec = codec
                        break

            pil_frame = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            vis_res, ann_pil = run_pothole_inference(
                pil_frame,
                weights_path=weights_path,
                conf_threshold=conf_threshold,
                weights_paths=weights_paths,
                ensemble_mode=ensemble_mode,
                min_votes=min_votes,
                imgsz=imgsz,
                iou_threshold=iou_threshold,
                use_demo_mode=use_demo_mode,
            )
            model_used_label = vis_res.model_used
            ann_bgr = cv2.cvtColor(np.array(ann_pil), cv2.COLOR_RGB2BGR)

            # Estampa de tiempo y resumen ligero sobre el fotograma anotado
            time_s = round(frame_idx / fps, 2)
            hud = f"t={time_s:05.2f}s | Frame #{frame_idx} | Baches: {vis_res.detections_count} | Sev: {vis_res.estimated_severity}"
            cv2.rectangle(ann_bgr, (8, 8), (min(width - 8, 520), 34), (27, 54, 93), -1)
            cv2.putText(ann_bgr, hud, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

            if writer is not None:
                if ann_bgr.shape[1] != width or ann_bgr.shape[0] != height:
                    ann_bgr = cv2.resize(ann_bgr, (width, height))
                writer.write(ann_bgr)

            sev_counts[vis_res.estimated_severity] = sev_counts.get(vis_res.estimated_severity, 0) + 1
            total_detections += vis_res.detections_count
            if vis_res.detections_count > 0:
                frames_with_potholes += 1
            if vis_res.is_low_light:
                low_light_frames += 1
            if vis_res.is_high_glare:
                high_glare_frames += 1

            row = {
                "frame_idx": frame_idx,
                "time_s": time_s,
                "detections_count": vis_res.detections_count,
                "area_px": vis_res.total_area_px,
                "area_rel_pct": vis_res.area_rel_pct,
                "estimated_severity": vis_res.estimated_severity,
                "avg_confidence": vis_res.avg_confidence,
                "mean_luminance": vis_res.mean_luminance,
                "glare_ratio_pct": vis_res.glare_ratio_pct,
                "is_low_light": vis_res.is_low_light,
                "is_high_glare": vis_res.is_high_glare,
                "latency_ms": vis_res.latency_ms,
            }
            timeline.append(row)

            if vis_res.detections_count > 0:
                sev_score = {"ALTA": 3, "MEDIA": 2, "BAJA": 1}.get(vis_res.estimated_severity, 0)
                candidate_keyframes.append({
                    "frame_idx": frame_idx,
                    "time_s": time_s,
                    "severity": vis_res.estimated_severity,
                    "sev_score": sev_score,
                    "detections_count": vis_res.detections_count,
                    "area_rel_pct": vis_res.area_rel_pct,
                    "avg_confidence": vis_res.avg_confidence,
                    "jpeg_bytes": _encode_bgr_to_jpeg_bytes(ann_bgr, quality=86),
                })

            analyzed_count += 1
            if progress_callback is not None:
                est_total = min(limit, max(1, (total_frames + step - 1) // step)) if total_frames > 0 else limit
                try:
                    progress_callback(min(1.0, analyzed_count / max(est_total, 1)), analyzed_count, frame_idx)
                except Exception:
                    pass

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    # Si ffmpeg está instalado en el sistema, convertir a H.264 (yuv420p) para reproducción directa en Chrome/Edge/Streamlit
    if out_video_str and Path(out_video_str).is_file() and Path(out_video_str).stat().st_size > 0:
        import shutil as _shutil
        import subprocess as _subprocess
        _ffmpeg_bin = _shutil.which("ffmpeg")
        if _ffmpeg_bin:
            _h264_tmp = str(Path(out_video_str).with_suffix(".h264.mp4"))
            try:
                _res_ff = _subprocess.run(
                    [
                        _ffmpeg_bin, "-y", "-i", out_video_str,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                        _h264_tmp,
                    ],
                    capture_output=True,
                    timeout=90,
                )
                if _res_ff.returncode == 0 and Path(_h264_tmp).is_file() and Path(_h264_tmp).stat().st_size > 0:
                    Path(_h264_tmp).replace(out_video_str)
                    out_codec = "h264"
            except Exception:
                if Path(_h264_tmp).is_file():
                    Path(_h264_tmp).unlink(missing_ok=True)

    # Seleccionar hasta 4 fotogramas clave diversos (priorizando severidad y área, evitando frames contiguos)
    candidate_keyframes.sort(key=lambda k: (k["sev_score"], k["area_rel_pct"], k["avg_confidence"]), reverse=True)
    selected_keyframes: List[Dict[str, Any]] = []
    min_gap_s = max(0.4, (total_frames / fps) / 10.0) if total_frames > 0 else 0.5
    for cand in candidate_keyframes:
        if len(selected_keyframes) >= 4:
            break
        if all(abs(cand["time_s"] - sel["time_s"]) >= min_gap_s for sel in selected_keyframes):
            selected_keyframes.append(cand)
    # Completar hasta 4 si el video es muy corto
    if len(selected_keyframes) < 4:
        used_ids = {k["frame_idx"] for k in selected_keyframes}
        for cand in candidate_keyframes:
            if len(selected_keyframes) >= 4:
                break
            if cand["frame_idx"] not in used_ids:
                selected_keyframes.append(cand)
                used_ids.add(cand["frame_idx"])
    selected_keyframes.sort(key=lambda k: k["time_s"])

    # Verificar que el video generado sea no vacío
    if out_video_str and (not Path(out_video_str).is_file() or Path(out_video_str).stat().st_size == 0):
        out_video_str = None

    avg_lat = round(float(np.mean([r["latency_ms"] for r in timeline])), 1) if timeline else 0.0
    max_area_rel = round(max((r["area_rel_pct"] for r in timeline), default=0.0), 2)
    max_sev = "ALTA" if sev_counts["ALTA"] > 0 else ("MEDIA" if sev_counts["MEDIA"] > 0 else ("BAJA" if sev_counts["BAJA"] > 0 else "SIN_DETECCION"))
    duration_s = round((total_frames / fps) if total_frames > 0 else (frame_idx / fps), 2)

    return {
        "summary": {
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "output_fps": round(out_fps, 2),
            "total_frames_video": total_frames or frame_idx,
            "duration_s": duration_s,
            "sample_every_n": step,
            "frames_analyzed": analyzed_count,
            "frames_with_potholes": frames_with_potholes,
            "total_detections": total_detections,
            "max_area_rel_pct": max_area_rel,
            "max_severity": max_sev,
            "severity_counts": sev_counts,
            "low_light_frames": low_light_frames,
            "high_glare_frames": high_glare_frames,
            "avg_latency_ms": avg_lat,
            "total_elapsed_s": round(time.perf_counter() - t_total, 2),
            "model_used": model_used_label,
            "output_codec": out_codec,
        },
        "timeline": timeline,
        "key_frames": selected_keyframes,
        "output_video_path": out_video_str,
    }
