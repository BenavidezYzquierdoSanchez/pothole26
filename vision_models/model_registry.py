"""Registro y auditoría de modelos entrenados YOLO26-seg (.pt y .onnx) para Baches Perú AI."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import pickletools
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_FILENAME = "models_registry.json"
SUPPORTED_MODEL_EXTENSIONS = (".pt", ".onnx")


def compute_file_sha256(path: Path) -> str:
    """Calcula el hash SHA-256 de un archivo de pesos."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_pt_checkpoint(pt_path: Path) -> Dict[str, Any]:
    """Extrae metadatos de entrenamiento desde un checkpoint .pt de Ultralytics sin ejecutar código."""
    pt_path = Path(pt_path)
    info: Dict[str, Any] = {
        "filename": pt_path.name,
        "format": "pt",
        "path": str(pt_path),
        "size_bytes": pt_path.stat().st_size if pt_path.is_file() else 0,
        "size_mb": round(pt_path.stat().st_size / (1024 * 1024), 2) if pt_path.is_file() else 0.0,
        "valid_archive": False,
        "architecture": "unknown",
        "task": "segment",
        "seed": None,
        "imgsz": 960,
        "epochs": None,
        "batch": None,
        "ultralytics_version": None,
        "trained_date": None,
        "val_metrics": {},
    }
    if not pt_path.is_file() or not zipfile.is_zipfile(pt_path):
        return info

    try:
        with zipfile.ZipFile(pt_path, "r") as z:
            pkl_candidates = [n for n in z.namelist() if n.endswith("data.pkl")]
            if not pkl_candidates:
                return info
            pkl_data = z.read(pkl_candidates[0])
            info["valid_archive"] = True

        ops = list(pickletools.genops(pkl_data))
        keys = {
            "date", "version", "epochs", "batch", "imgsz", "seed", "yaml_file",
            "project", "fitness", "task",
            "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)",
            "metrics/precision(M)", "metrics/recall(M)", "metrics/mAP50(M)", "metrics/mAP50-95(M)",
        }
        found: Dict[str, Any] = {}
        for i, (_, arg, _) in enumerate(ops):
            if isinstance(arg, str) and arg in keys and arg not in found:
                for j in range(i + 1, min(i + 5, len(ops))):
                    nop, narg, _ = ops[j]
                    if nop.name in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
                        continue
                    if nop.name in (
                        "SHORT_BINUNICODE", "BINUNICODE", "BINFLOAT",
                        "BININT", "BININT1", "BININT2", "INT", "FLOAT",
                        "NONE", "NEWTRUE", "NEWFALSE",
                    ):
                        found[arg] = narg
                    break

        info["architecture"] = str(found.get("yaml_file", "yolo26s-seg.yaml")).replace(".yaml", "")
        info["task"] = str(found.get("task", "segment"))
        info["seed"] = int(found["seed"]) if found.get("seed") is not None else None
        info["imgsz"] = int(found["imgsz"]) if found.get("imgsz") is not None else 960
        info["epochs"] = int(found["epochs"]) if found.get("epochs") is not None else None
        info["batch"] = int(found["batch"]) if found.get("batch") is not None else None
        info["ultralytics_version"] = str(found["version"]) if found.get("version") else None
        info["trained_date"] = str(found["date"]) if found.get("date") else None
        info["val_metrics"] = {
            "box_precision": round(float(found.get("metrics/precision(B)", 0.0)), 4),
            "box_recall": round(float(found.get("metrics/recall(B)", 0.0)), 4),
            "box_map50": round(float(found.get("metrics/mAP50(B)", 0.0)), 4),
            "box_map50_95": round(float(found.get("metrics/mAP50-95(B)", 0.0)), 4),
            "mask_precision": round(float(found.get("metrics/precision(M)", 0.0)), 4),
            "mask_recall": round(float(found.get("metrics/recall(M)", 0.0)), 4),
            "mask_map50": round(float(found.get("metrics/mAP50(M)", 0.0)), 4),
            "mask_map50_95": round(float(found.get("metrics/mAP50-95(M)", 0.0)), 4),
            "fitness": round(float(found.get("fitness", 0.0)), 5),
        }
    except Exception:
        pass
    return info


def inspect_onnx_model(onnx_path: Path) -> Dict[str, Any]:
    """Inspecciona un modelo .onnx (forma de entrada, resolución, layout NCHW/NHWC, tarea y metadatos Ultralytics)."""
    onnx_path = Path(onnx_path)
    size_bytes = onnx_path.stat().st_size if onnx_path.is_file() else 0
    info: Dict[str, Any] = {
        "filename": onnx_path.name,
        "format": "onnx",
        "path": str(onnx_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2) if size_bytes else 0.0,
        "valid_onnx": False,
        "architecture": "onnx-yolo-seg",
        "task": "segment",
        "seed": None,
        "imgsz": 640,
        "input_height": None,
        "input_width": None,
        "fixed_input_size": False,
        "input_layout": "NCHW",
        "input_type": "float32",
        "input_name": None,
        "output_shapes": [],
        "classes": ["Pothole"],
        "epochs": None,
        "batch": 1,
        "ultralytics_version": None,
        "trained_date": None,
        "end2end": None,
        "val_metrics": {},
    }
    if not onnx_path.is_file() or size_bytes < 16:
        return info

    # Intentar inspección completa mediante ONNX Runtime
    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inputs = sess.get_inputs()
        outputs = sess.get_outputs()
        info["valid_onnx"] = True
        info["output_shapes"] = [list(o.shape) for o in outputs]

        if inputs:
            in0 = inputs[0]
            info["input_name"] = in0.name
            info["input_type"] = "float16" if "float16" in str(in0.type).lower() else "float32"
            shape = list(in0.shape)
            if len(shape) == 4:
                # Detectar NCHW [1, 3, H, W] vs NHWC [1, H, W, 3]
                if shape[1] == 3 and shape[3] != 3:
                    info["input_layout"] = "NCHW"
                    ih, iw = shape[2], shape[3]
                elif shape[3] == 3 and shape[1] != 3:
                    info["input_layout"] = "NHWC"
                    ih, iw = shape[1], shape[2]
                else:
                    info["input_layout"] = "NCHW"
                    ih, iw = shape[2], shape[3]

                if isinstance(ih, int) and isinstance(iw, int) and ih > 0 and iw > 0:
                    info["input_height"] = int(ih)
                    info["input_width"] = int(iw)
                    info["imgsz"] = int(max(ih, iw))
                    info["fixed_input_size"] = True

        # Inferir tarea (segment vs detect) según tensores de salida
        has_proto_4d = any(len(o.shape) == 4 for o in outputs)
        info["task"] = "segment" if has_proto_4d else "detect"

        # Leer metadatos incrustados por Ultralytics (si existen)
        meta = sess.get_modelmeta()
        cmap = dict(getattr(meta, "custom_metadata_map", {}) or {})
        if cmap.get("task"):
            info["task"] = str(cmap["task"])
        if cmap.get("description"):
            desc = str(cmap["description"])
            for tok in ("yolo26x-seg", "yolo26l-seg", "yolo26m-seg", "yolo26s-seg", "yolo26n-seg", "yolo11s-seg", "yolo11n-seg", "yolov8s-seg", "yolov8n-seg"):
                if tok in desc.lower():
                    info["architecture"] = tok
                    break
        if cmap.get("version"):
            info["ultralytics_version"] = str(cmap["version"])
        if cmap.get("date"):
            info["trained_date"] = str(cmap["date"])
        if cmap.get("end2end") is not None:
            info["end2end"] = str(cmap["end2end"]).lower() == "true"
        if cmap.get("imgsz") and not info["fixed_input_size"]:
            try:
                parsed_sz = ast.literal_eval(str(cmap["imgsz"]))
                if isinstance(parsed_sz, (list, tuple)) and parsed_sz:
                    info["imgsz"] = int(parsed_sz[0])
                elif isinstance(parsed_sz, int):
                    info["imgsz"] = int(parsed_sz)
            except Exception:
                pass
        if cmap.get("names"):
            try:
                parsed_names = ast.literal_eval(str(cmap["names"]))
                if isinstance(parsed_names, dict):
                    info["classes"] = [str(v) for _, v in sorted(parsed_names.items())]
                elif isinstance(parsed_names, list):
                    info["classes"] = [str(v) for v in parsed_names]
            except Exception:
                pass
        return info
    except Exception:
        pass

    # Respaldo liviano si onnxruntime no está instalado: validar cabecera binaria básica
    try:
        header = onnx_path.read_bytes()[:4096]
        if b"onnx" in header.lower() or b"pytorch" in header.lower() or b"ultralytics" in header.lower() or size_bytes > 1024:
            info["valid_onnx"] = True
    except Exception:
        pass
    return info


def discover_trained_models(models_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Descubre todos los pesos .pt y .onnx disponibles en models/ y los enriquece con models_registry.json."""
    target_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
    if not target_dir.exists():
        return []

    registry_by_file: Dict[str, Dict[str, Any]] = {}
    reg_file = target_dir / REGISTRY_FILENAME
    if reg_file.is_file():
        try:
            raw = json.loads(reg_file.read_text(encoding="utf-8"))
            for item in raw.get("models", []):
                fname = item.get("filename")
                if fname:
                    registry_by_file[fname] = item
        except Exception:
            pass

    discovered: List[Dict[str, Any]] = []
    candidate_files = sorted(
        [p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_MODEL_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )

    for weight_file in candidate_files:
        ext = weight_file.suffix.lower().lstrip(".")
        base = dict(registry_by_file.get(weight_file.name, {}))
        if not base:
            if ext == "onnx":
                inspected = inspect_onnx_model(weight_file)
                base = {
                    "id": weight_file.stem,
                    "filename": weight_file.name,
                    "format": "onnx",
                    "rel_path": f"models/{weight_file.name}",
                    "label": f"ONNX {inspected['architecture'].upper()} ({weight_file.name})",
                    "is_default": False,
                    "architecture": inspected["architecture"],
                    "task": inspected["task"],
                    "classes": inspected["classes"],
                    "seed": None,
                    "imgsz": inspected["imgsz"],
                    "input_layout": inspected["input_layout"],
                    "fixed_input_size": inspected["fixed_input_size"],
                    "epochs": None,
                    "batch": inspected["batch"],
                    "ultralytics_version": inspected["ultralytics_version"],
                    "trained_date": inspected["trained_date"],
                    "size_bytes": inspected["size_bytes"],
                    "size_mb": inspected["size_mb"],
                    "sha256": None,
                    "val_metrics": {},
                }
            else:
                inspected = inspect_pt_checkpoint(weight_file)
                base = {
                    "id": weight_file.stem,
                    "filename": weight_file.name,
                    "format": "pt",
                    "rel_path": f"models/{weight_file.name}",
                    "label": f"{inspected['architecture'].upper()} ({weight_file.name})",
                    "is_default": weight_file.name == "exp-v3.pt",
                    "architecture": inspected["architecture"],
                    "task": inspected["task"],
                    "classes": ["Pothole"],
                    "seed": inspected["seed"],
                    "imgsz": inspected["imgsz"],
                    "epochs": inspected["epochs"],
                    "batch": inspected["batch"],
                    "ultralytics_version": inspected["ultralytics_version"],
                    "trained_date": inspected["trained_date"],
                    "size_bytes": inspected["size_bytes"],
                    "size_mb": inspected["size_mb"],
                    "sha256": None,
                    "val_metrics": inspected["val_metrics"],
                }
        else:
            base.setdefault("format", ext)

        base["abs_path"] = str(weight_file.resolve())
        base["exists"] = weight_file.is_file()
        discovered.append(base)

    # Ordenar: modelo por defecto primero (exp-v3.pt), luego .onnx / .pt por nombre
    discovered.sort(key=lambda m: (not bool(m.get("is_default", False)), str(m.get("filename", ""))))
    return discovered


def get_default_model_path(models_dir: Optional[Path] = None) -> Optional[str]:
    """Resuelve la ruta al modelo por defecto (env YOLO_WEIGHTS_PATH -> models/exp-v3.pt -> primer modelo)."""
    env_w = os.getenv("YOLO_WEIGHTS_PATH", "").strip()
    if env_w:
        p = Path(env_w)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.is_file():
            return str(p.resolve())

    models = discover_trained_models(models_dir=models_dir)
    if models:
        return str(models[0]["abs_path"])
    return None


def check_yolo_runtime() -> Dict[str, Any]:
    """Verifica disponibilidad de PyTorch/Ultralytics (.pt) y ONNX Runtime / OpenCV DNN (.onnx)."""
    status: Dict[str, Any] = {
        "torch_installed": False,
        "torch_version": None,
        "ultralytics_installed": False,
        "ultralytics_version": None,
        "yolo26_compatible": False,
        "onnxruntime_installed": False,
        "onnxruntime_version": None,
        "onnxruntime_providers": [],
        "cv2_dnn_available": False,
        "onnx_ready": False,
        "pt_ready": False,
        "device": "cpu",
        "cuda_available": False,
        "gpu_name": None,
        "ready": False,
        "message": "",
    }
    try:
        import torch  # type: ignore

        status["torch_installed"] = True
        status["torch_version"] = getattr(torch, "__version__", "unknown")
        if torch.cuda.is_available():
            status["cuda_available"] = True
            status["device"] = "cuda:0"
            try:
                status["gpu_name"] = torch.cuda.get_device_name(0)
            except Exception:
                status["gpu_name"] = "CUDA GPU"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            status["device"] = "mps"
    except Exception:
        pass

    try:
        import ultralytics  # type: ignore

        u_ver = str(getattr(ultralytics, "__version__", "0.0.0"))
        status["ultralytics_installed"] = True
        status["ultralytics_version"] = u_ver
        parts = [int(x) for x in u_ver.split(".")[:2] if x.isdigit()]
        status["yolo26_compatible"] = len(parts) >= 2 and (parts[0] > 8 or (parts[0] == 8 and parts[1] >= 4))
    except Exception:
        pass

    try:
        import onnxruntime as ort  # type: ignore

        status["onnxruntime_installed"] = True
        status["onnxruntime_version"] = str(getattr(ort, "__version__", "unknown"))
        status["onnxruntime_providers"] = list(ort.get_available_providers())
    except Exception:
        pass

    try:
        import cv2  # type: ignore

        status["cv2_dnn_available"] = hasattr(cv2, "dnn") and hasattr(cv2.dnn, "readNetFromONNX")
    except Exception:
        pass

    status["pt_ready"] = bool(status["torch_installed"] and status["ultralytics_installed"])
    status["onnx_ready"] = bool(status["onnxruntime_installed"] or status["cv2_dnn_available"])
    status["ready"] = bool(status["pt_ready"] or status["onnxruntime_installed"])

    parts_msg: List[str] = []
    if status["pt_ready"]:
        dev_label = status["gpu_name"] or status["device"].upper()
        compat_note = "" if status["yolo26_compatible"] else " (recomendado ultralytics>=8.4.144)"
        parts_msg.append(f"Ultralytics {status['ultralytics_version']} + PyTorch {status['torch_version']} ({dev_label}){compat_note}")
    if status["onnxruntime_installed"]:
        prov_lbl = "CUDA" if "CUDAExecutionProvider" in status["onnxruntime_providers"] else "CPU"
        parts_msg.append(f"ONNX Runtime {status['onnxruntime_version']} ({prov_lbl}) listo para `.onnx`")
    elif status["cv2_dnn_available"]:
        parts_msg.append("OpenCV DNN disponible para `.onnx` (instale `onnxruntime` para mayor velocidad)")

    if parts_msg:
        status["message"] = " | ".join(parts_msg) + "."
    else:
        status["message"] = (
            "No se detectó Ultralytics ni ONNX Runtime (respaldo OpenCV activo). "
            "Ejecute: pip install onnxruntime>=1.18.0 ultralytics>=8.4.144"
        )
    return status
