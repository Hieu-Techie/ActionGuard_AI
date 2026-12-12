"""
export_onnx.py — Export Stage-1 YOLO-Pose & Stage-2B YOLO-Obj to static FP32 ONNX for fast CPU inference.

Usage:
    python scripts/export_onnx.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Guard against read-only APPDATA restrictions before importing ultralytics
if "YOLO_CONFIG_DIR" not in os.environ:
    os.environ["YOLO_CONFIG_DIR"] = tempfile.gettempdir()

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def _export_one(pt_name: str, *, imgsz: int) -> Path:
    pt_path = MODELS_DIR / pt_name
    if not pt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {pt_path}")

    print(f"Exporting {pt_path.name} -> ONNX (FP32, dynamic imgsz={imgsz})...")
    model = YOLO(str(pt_path))
    out_file = Path(
        str(
            model.export(
                format="onnx",
                imgsz=int(imgsz),
                dynamic=True,
                simplify=False,
                half=False,
            )
        )
    )
    print(f"Saved: {out_file} ({out_file.stat().st_size / (1024 * 1024):.1f} MB)")
    return out_file


def main() -> None:
    _export_one("yolo_pose_pretrained.pt", imgsz=640)
    _export_one("yolo_obj_pretrained.pt", imgsz=320)
    print("Done! Static ONNX models are ready for ONNX Runtime CPU acceleration.")


if __name__ == "__main__":
    main()
