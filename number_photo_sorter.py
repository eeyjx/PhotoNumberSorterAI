from __future__ import annotations

import csv
import json
import math
import os
import queue
import re
import shutil
import sys
import threading
import traceback
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps, ImageTk

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

import tkinter as tk
from tkinter import filedialog, messagebox

try:
    import ttkbootstrap as ttk
    BOOTSTRAP_AVAILABLE = True
    BaseWindow = ttk.Window
except Exception:
    from tkinter import ttk
    BOOTSTRAP_AVAILABLE = False
    BaseWindow = tk.Tk

# PaddleOCR downloads official models from Hugging Face by default. In mainland-China
# networks this can fail or time out. PaddleOCR officially supports BOS as an alternate
# model source, so use it unless the user has explicitly set another source.
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")

APP_NAME = "AI 编号照片分类器"
APP_VERSION = "3.1"
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif"}
GROUP_RE = re.compile(r"^(\d{3})")

# Four-character equipment/photo identifiers used by this workflow:
# D + 3 digits (e.g. D016) OR 4 digits (e.g. 1836).
CONFUSION_TO_DIGIT = {
    "O": "0", "Q": "0",
    "I": "1", "L": "1", "|": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}

# English translations for visible UI text. Internal classification status strings stay
# unchanged so CSV reports and output-folder routing remain backward compatible.
EN_UI = {
    "AI 编号照片分类器": "AI Number Photo Sorter",
    "人工核查 CSV 驱动 · 小目标 / 倾斜红色编号自动定位 · 冲突安全检查": "Verified CSV workflow · small/rotated red-code detection · conflict-safe sorting",
    "语言": "Language",
    "任务输入": "Task Input",
    "分类准则 CSV": "Verified Mapping CSV",
    "选择并导入": "Select & Import",
    "生成模板": "Create Template",
    "待分类照片": "Photos to Sort",
    "选择目录": "Browse",
    "输出目录": "Output Folder",
    "打开输出": "Open Output",
    "分类组": "Groups",
    "有效编号": "Valid Codes",
    "冲突编号": "Conflicts",
    "本次可分类": "Matched",
    "识别与整理设置": "Recognition & Sorting",
    "OCR 最低置信度": "Minimum OCR Confidence",
    "复制原图（推荐）": "Copy originals (recommended)",
    "移动原图": "Move originals",
    "自动定位小号 / 倾斜红色编号": "Auto-locate small / rotated red codes",
    "限定搜索范围": "Set Search Region",
    "清除范围": "Clear Region",
    "一键分析并分类": "Analyze & Sort",
    "仅分析照片": "Analyze Only",
    "执行分类": "Sort Files",
    "导出定位样例": "Export Locator Samples",
    "冲突详情": "Conflict Details",
    "重新加载 CSV": "Reload CSV",
    "打开 CSV": "Open CSV",
    "分类准则": "Mapping",
    "识别结果": "Recognition Results",
    "运行日志": "Runtime Log",
    "目标文件夹": "Target Folder",
    "编号数": "Code Count",
    "编号示例": "Code Examples",
    "冲突": "Conflicts",
    "图片": "Image",
    "识别编号": "Recognized Code",
    "置信度": "Confidence",
    "状态": "Status",
    "匹配方式": "Match Method",
    "请先导入人工核查过的分类 CSV，然后选择照片目录。": "Import a verified mapping CSV, then select the photo folder.",
    "未加载分类准则": "No mapping loaded",
    "自动定位已开启 · 未限定人工搜索范围": "Auto-location enabled · no manual search region",
    "分类准则已加载。可以直接分析照片，或使用“一键分析并分类”。": "Mapping loaded. You can analyze photos or run Analyze & Sort.",
    "选择一张有编号的代表照片用于框选": "Select a representative photo containing a code",
    "所有文件": "All files",
    "无法打开图片": "Cannot Open Image",
    "限定编号搜索范围 · {name}": "Set Code Search Region · {name}",
    "拖动鼠标框一个较大的搜索区域即可。程序仍会在区域内部自动寻找小号或倾斜编号。": "Drag a broad search region. The program will still locate small or rotated codes inside it.",
    "未框选": "No Region Selected",
    "请先用鼠标框出搜索区域。": "Draw a search region first.",
    "确定": "OK",
    "取消": "Cancel",
    "路径错误": "Invalid Path",
    "请先选择待分类照片目录和输出目录。": "Select both the photo folder and output folder first.",
    "保存分类 CSV 模板": "Save Mapping CSV Template",
    "模板已生成": "Template Created",
    "选择人工核查的编号映射 CSV": "Select a verified mapping CSV",
    "CSV 加载失败": "CSV Load Failed",
    "选择待分类照片目录": "Select Photo Folder",
    "选择输出目录": "Select Output Folder",
    "提示": "Information",
    "请先选择输出目录。": "Select an output folder first.",
    "无法打开": "Cannot Open",
    "请先导入人工核查 CSV。": "Import a verified CSV first.",
    "文件位置": "File Location",
    "找不到 CSV": "CSV Not Found",
    "加载失败": "Load Failed",
    "冲突检查": "Conflict Check",
    "当前 CSV 未发现跨文件夹重复编号。": "No cross-folder duplicate codes were found in the current CSV.",
    "冲突编号 · {count} 项": "Conflicting Codes · {count}",
    "正在运行": "Task Running",
    "当前任务尚未完成。": "The current task is still running.",
    "无法开始": "Cannot Start",
    "请先分析照片。": "Analyze the photos first.",
    "确认执行": "Confirm Sorting",
    "移动原图确认": "Confirm Moving Originals",
    "错误": "Error",
}

STATUS_EN = {
    "已匹配": "Matched",
    "编号冲突": "Conflict",
    "编号不在要求中": "Code not in mapping",
    "识别错误": "Recognition error",
    "未识别编号": "No code recognized",
    "源文件不存在": "Source file missing",
}


@dataclass
class OCRToken:
    text: str
    score: float
    box: tuple[float, float, float, float]

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class MappingRow:
    group: str
    code: str
    source_file: str
    raw_text: str
    confidence: float
    enabled: str = "Y"


@dataclass
class PhotoResult:
    source: str
    filename: str
    recognized_code: str
    all_candidates: str
    group: str
    confidence: float
    status: str
    matched_by: str
    destination: str = ""
    error: str = ""


class PaddleOCREngine:
    """
    Local OCR engine.

    The engine uses two paths:
      1) Full OCR pipeline for ordinary photos when the code location is unknown.
      2) Recognition-only models for tight crops / handwritten notebook rows.

    The second path deliberately bypasses text detection. This is important for this
    dataset because ruled lines and handwriting often cause the detector to return no box
    even when the crop clearly contains a code.
    """

    LINE_MODEL_NAMES = (
        "en_PP-OCRv5_mobile_rec",   # English + digits, fast handwriting-oriented vote
        "PP-OCRv6_medium_rec",     # current high-accuracy universal recognizer
    )

    def __init__(self, logger):
        self.logger = logger
        self._ocr = None
        self._line_models = {}
        self._general_disabled = False
        self._general_error = ""
        self._general_fail_count = 0
        self._text_detector = None
        self._text_detector_disabled = False
        self._text_detector_error = ""

    def load(self):
        """Load the general OCR pipeline with a compatibility-first configuration.

        Try supported detector configurations for ordinary photos. If none can be
        initialized, disable this path while retaining recognition-only processing.
        """
        if self._ocr is not None or self._general_disabled:
            return
        try:
            from paddleocr import PaddleOCR
        except Exception as exc:
            self._general_disabled = True
            self._general_error = f"PaddleOCR 导入失败：{type(exc).__name__}: {exc}"
            self.logger(f"⚠ {self._general_error}")
            return

        attempts = [
            ("默认 PP-OCRv6 / 英文数字 / CPU", dict(
                lang="en",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                device="cpu",
            )),
            ("默认 PP-OCRv6 / 通用 / CPU", dict(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                device="cpu",
            )),
            ("PP-OCRv5 / 英文数字 / CPU", dict(
                ocr_version="PP-OCRv5",
                lang="en",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                device="cpu",
            )),
        ]
        errors = []
        for label, kwargs in attempts:
            try:
                self.logger(f"正在加载通用 OCR：{label}……")
                self._ocr = PaddleOCR(**kwargs)
                self.logger(f"通用 OCR 已加载：{label}")
                self._general_error = ""
                return
            except Exception as exc:
                errors.append(f"{label}: {type(exc).__name__}: {exc}")
                self._ocr = None

        self._general_disabled = True
        self._general_error = " | ".join(errors[-3:])
        self.logger("⚠ 通用 OCR 检测管线初始化失败。v3.1 将继续使用“旋转红字定位 / 分块小目标搜索 / 识别器直读 ROI”而不是整批报错。")
        self.logger(f"⚠ 初始化详情：{self._general_error}")

    def _load_text_detector(self):
        """Load a dedicated text detector used only for automatic number-region proposals.

        This is intentionally separate from the full OCR pipeline.  The detector's job is
        only to return boxes; every box is then passed through the recognition-only ensemble
        and finally checked against the requirement whitelist.
        """
        if self._text_detector is not None or self._text_detector_disabled:
            return self._text_detector
        try:
            from paddleocr import TextDetection
            self.logger("正在加载 PP-OCRv6 自动文字定位模型（small）……")
            attempts = [
                dict(model_name="PP-OCRv6_small_det", device="cpu", thresh=0.20,
                     box_thresh=0.38, unclip_ratio=1.55, limit_side_len=1600),
                dict(model_name="PP-OCRv6_small_det", device="cpu"),
                dict(device="cpu"),
            ]
            last = None
            for kwargs in attempts:
                try:
                    self._text_detector = TextDetection(**kwargs)
                    self.logger("自动文字定位模型已加载。")
                    return self._text_detector
                except Exception as exc:
                    last = exc
            raise last or RuntimeError("TextDetection 初始化失败")
        except Exception as exc:
            self._text_detector_disabled = True
            self._text_detector_error = f"{type(exc).__name__}: {exc}"
            self.logger(f"⚠ 自动文字定位模型不可用；仍会使用红色编号视觉定位：{self._text_detector_error}")
            return None

    def detect_text_regions(self, image: Image.Image, max_regions: int = 18) -> list[tuple[tuple[int, int, int, int], float]]:
        """Return likely text bounding boxes, largest/most code-like candidates first."""
        model = self._load_text_detector()
        if model is None:
            return []
        orig_w, orig_h = image.size
        arr = self._image_to_numpy(image, max_side=2200)
        ih, iw = arr.shape[:2]
        sx = orig_w / max(1.0, float(iw))
        sy = orig_h / max(1.0, float(ih))
        try:
            try:
                output = model.predict(
                    input=arr, batch_size=1, limit_side_len=1600, limit_type="max",
                    thresh=0.18, box_thresh=0.34, unclip_ratio=1.45,
                )
            except TypeError:
                output = model.predict(input=arr, batch_size=1)
            found: list[tuple[tuple[int, int, int, int], float, float]] = []
            for res in output:
                data = self._extract_json(res)
                polys = data.get("dt_polys", None)
                if polys is None:
                    polys = []
                raw_scores = data.get("dt_scores", None)
                scores = list(raw_scores) if raw_scores is not None else []
                for i, poly in enumerate(polys):
                    pp = np.asarray(poly, dtype=float).reshape(-1, 2)
                    if pp.size == 0:
                        continue
                    x1 = max(0, int(np.floor(pp[:, 0].min())))
                    y1 = max(0, int(np.floor(pp[:, 1].min())))
                    x2 = min(iw, int(np.ceil(pp[:, 0].max())))
                    y2 = min(ih, int(np.ceil(pp[:, 1].max())))
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 18 or bh < 10:
                        continue
                    aspect = bw / max(1.0, float(bh))
                    area_ratio = (bw * bh) / max(1.0, float(iw * ih))
                    # Four-character equipment labels are usually wider than tall; allow a
                    # broad range because perspective and detector unclip can enlarge boxes.
                    if not (1.15 <= aspect <= 8.5):
                        continue
                    if not (0.00008 <= area_ratio <= 0.20):
                        continue
                    score = float(scores[i]) if i < len(scores) else 0.0
                    # Geometric preference around a four-character line (roughly 2-5:1).
                    geom = max(0.0, 1.0 - abs(aspect - 3.0) / 5.0)
                    # Return coordinates in the caller's original image space even when
                    # detector input was downscaled for speed.
                    obox = (
                        max(0, int(round(x1 * sx))), max(0, int(round(y1 * sy))),
                        min(orig_w, int(round(x2 * sx))), min(orig_h, int(round(y2 * sy))),
                    )
                    found.append((obox, score, geom))
            found.sort(key=lambda x: (x[1] + 0.25 * x[2], (x[0][2]-x[0][0])*(x[0][3]-x[0][1])), reverse=True)
            # De-duplicate heavily overlapping detector boxes.
            kept: list[tuple[tuple[int, int, int, int], float]] = []
            def iou(a, b):
                ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
                ix1, iy1 = max(ax1,bx1), max(ay1,by1)
                ix2, iy2 = min(ax2,bx2), min(ay2,by2)
                inter = max(0, ix2-ix1) * max(0, iy2-iy1)
                ua = max(1,(ax2-ax1)*(ay2-ay1)) + max(1,(bx2-bx1)*(by2-by1)) - inter
                return inter / ua
            for box, score, _geom in found:
                if any(iou(box, b) > 0.72 for b, _ in kept):
                    continue
                kept.append((box, score))
                if len(kept) >= max_regions:
                    break
            return kept
        except Exception as exc:
            self._text_detector_error = f"{type(exc).__name__}: {exc}"
            self.logger(f"⚠ 自动文字定位推理失败，本图继续使用颜色/通用 OCR 兜底：{self._text_detector_error}")
            return []

    def _load_line_model(self, model_name: str):
        if model_name in self._line_models:
            return self._line_models[model_name]
        try:
            from paddleocr import TextRecognition
        except Exception as exc:
            raise RuntimeError(
                "当前 PaddleOCR 版本缺少 TextRecognition 接口，请重新运行 setup_windows.bat。\n"
                f"原始错误：{exc}"
            ) from exc
        self.logger(f"正在加载手写行识别模型：{model_name}（首次运行会下载模型）……")
        model = TextRecognition(model_name=model_name)
        self._line_models[model_name] = model
        self.logger(f"手写行识别模型已加载：{model_name}")
        return model

    @staticmethod
    def _image_to_numpy(image: Image.Image, max_side: int = 2800) -> np.ndarray:
        image = ImageOps.exif_transpose(image).convert("RGB")
        w, h = image.size
        side = max(w, h)
        if side > max_side:
            scale = max_side / side
            image = image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        return np.asarray(image)

    @staticmethod
    def _extract_json(result_obj) -> dict:
        raw = getattr(result_obj, "json", None)
        if callable(raw):
            raw = raw()
        if raw is None:
            return {}
        if isinstance(raw, str):
            raw = json.loads(raw)
        if isinstance(raw, dict) and isinstance(raw.get("res"), dict):
            return raw["res"]
        return raw if isinstance(raw, dict) else {}

    def predict(self, image: Image.Image, enhanced: bool = False) -> list[OCRToken]:
        """Safe full OCR detection + recognition.

        Any detector/runtime failure returns an empty token list instead of propagating
        an exception.  The caller can then fall back to recognition-only ROI reading.
        """
        self.load()
        if self._ocr is None:
            return []
        if enhanced:
            gray = ImageOps.grayscale(ImageOps.exif_transpose(image))
            gray = ImageOps.autocontrast(gray, cutoff=1)
            gray = ImageEnhance.Contrast(gray).enhance(1.45)
            gray = gray.filter(ImageFilter.UnsharpMask(radius=1.4, percent=190, threshold=2))
            image = gray.convert("RGB")

        arr = self._image_to_numpy(image)
        try:
            try:
                results = self._ocr.predict(
                    arr,
                    text_rec_score_thresh=0.0,
                    text_det_limit_side_len=2000,
                    text_det_limit_type="max",
                )
            except TypeError:
                results = self._ocr.predict(arr)

            tokens: list[OCRToken] = []
            for result in results:
                data = self._extract_json(result)
                texts = list(data.get("rec_texts", []) or [])
                scores = list(data.get("rec_scores", []) or [])
                boxes = data.get("rec_boxes", None)
                polys = data.get("rec_polys", None)

                if boxes is not None:
                    boxes_arr = np.asarray(boxes)
                else:
                    boxes_arr = np.empty((0, 4))

                for i, text in enumerate(texts):
                    text = str(text or "").strip()
                    if not text:
                        continue
                    try:
                        score = float(scores[i]) if i < len(scores) else 0.0
                    except Exception:
                        score = 0.0
                    box = (0.0, 0.0, 0.0, 0.0)
                    try:
                        if len(boxes_arr) > i:
                            b = np.asarray(boxes_arr[i], dtype=float).reshape(-1)
                            if len(b) >= 4:
                                box = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                        elif polys is not None and len(polys) > i:
                            pp = np.asarray(polys[i], dtype=float).reshape(-1, 2)
                            box = (float(pp[:, 0].min()), float(pp[:, 1].min()), float(pp[:, 0].max()), float(pp[:, 1].max()))
                    except Exception:
                        pass
                    tokens.append(OCRToken(text=text, score=score, box=box))
            return tokens
        except Exception as exc:
            # One bad inference must not turn every image into [识别错误].
            self._general_error = f"{type(exc).__name__}: {exc}"
            self._general_fail_count += 1
            self.logger(f"⚠ 通用 OCR 本次推理失败，已切换 ROI 直读兜底：{self._general_error}")
            if self._general_fail_count >= 2:
                self.logger("⚠ 通用 OCR 已连续失败 2 次，本批次停止调用检测管线，避免每张图片重复报错。")
                self._general_disabled = True
                self._ocr = None
            return []

    def recognize_lines(self, images: list[Image.Image], model_name: str, batch_size: int = 16) -> list[tuple[str, float]]:
        """Recognition only: every input image is assumed to contain one text line."""
        if not images:
            return []
        model = self._load_line_model(model_name)
        arrays = [self._image_to_numpy(im, max_side=1800) for im in images]
        try:
            output = model.predict(input=arrays, batch_size=max(1, min(batch_size, len(arrays))))
        except TypeError:
            output = model.predict(arrays, batch_size=max(1, min(batch_size, len(arrays))))
        rows: list[tuple[str, float]] = []
        for res in output:
            data = self._extract_json(res)
            text = str(data.get("rec_text", "") or "").strip()
            try:
                score = float(data.get("rec_score", 0.0) or 0.0)
            except Exception:
                score = 0.0
            rows.append((text, score))
        # Some versions may omit failed samples. Keep positional length stable.
        if len(rows) < len(images):
            rows.extend([("", 0.0)] * (len(images) - len(rows)))
        return rows[:len(images)]

    def recognize_line_ensemble(self, image: Image.Image) -> list[tuple[str, float, str]]:
        """Run recognition-only models on several preprocessed variants of one crop."""
        variants = make_line_variants(image)
        outputs: list[tuple[str, float, str]] = []
        # Fast/specialized English recognizer first.
        for model_name in self.LINE_MODEL_NAMES:
            try:
                recs = self.recognize_lines(variants, model_name=model_name, batch_size=len(variants))
                for (text, score), variant_name in zip(recs, ["gray", "binary"]):
                    if text:
                        outputs.append((text, score, f"{model_name}:{variant_name}"))
            except Exception as exc:
                self.logger(f"⚠ 行识别模型 {model_name} 失败：{exc}")
        return outputs



class RapidOCREngine:
    """Independent ONNX OCR fallback used mainly for the printed red number cards.

    This intentionally does not depend on PaddlePaddle.  If PaddleOCR is healthy, both
    engines can vote; if PaddleOCR has a runtime/API problem, RapidOCR can still read the
    isolated number line.  The default RapidOCR wheel bundles compact OCR models.
    """

    def __init__(self, logger):
        self.logger = logger
        self._engine = None
        self._disabled = False
        self._error = ""

    def load(self):
        if self._engine is not None or self._disabled:
            return
        try:
            from rapidocr import RapidOCR
            self.logger("正在加载 RapidOCR/ONNX 备用识别器……")
            self._engine = RapidOCR()
            self.logger("RapidOCR/ONNX 备用识别器已加载。")
        except Exception as exc:
            self._disabled = True
            self._error = f"{type(exc).__name__}: {exc}"
            self.logger(f"⚠ RapidOCR 不可用，将继续使用 PaddleOCR：{self._error}")

    @staticmethod
    def _to_bgr(image: Image.Image) -> np.ndarray:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def recognize_line(self, image: Image.Image) -> list[tuple[str, float, str]]:
        """Recognition-only on an already isolated text line."""
        self.load()
        if self._engine is None:
            return []
        arr = self._to_bgr(image)
        try:
            result = self._engine(arr, use_det=False, use_cls=False, use_rec=True)
            txts = list(getattr(result, "txts", ()) or ())
            scores = list(getattr(result, "scores", ()) or ())
            out = []
            for i, text in enumerate(txts):
                text = str(text or "").strip()
                if not text:
                    continue
                try:
                    score = float(scores[i]) if i < len(scores) else 0.0
                except Exception:
                    score = 0.0
                out.append((text, score, "RapidOCR:rec-only"))
            return out
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self.logger(f"⚠ RapidOCR 单行识别失败：{self._error}")
            return []


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").upper()
    s = s.replace("：", ":")
    return s


# Classification identifiers are not assumed to be exactly 9999 or D999.
# Verified data already contains D1000 and DI51.  Keep a practical upper bound only
# to reject whole sentences accidentally returned by OCR.
CODE_MIN_LEN = 2
CODE_MAX_LEN = 16


def clean_code_token(raw: str) -> Optional[str]:
    """Return a source-preserving alphanumeric identifier, or None.

    Length is flexible.  The exact letters are preserved: ``DI51`` stays ``DI51``.
    OCR-confusion aliases (I/1, O/0, etc.) are generated separately for matching.
    """
    t = normalize_text(raw).replace("|", "I")
    t = re.sub(r"\s+", "", t)
    t = re.sub(r"[^A-Z0-9]", "", t)
    if not (CODE_MIN_LEN <= len(t) <= CODE_MAX_LEN):
        return None
    if not any(ch.isdigit() for ch in t):
        return None
    return t


def canonicalize_code(raw: str) -> Optional[str]:
    """Return a confusion-normalized alias without changing the stored exact code."""
    t = clean_code_token(raw)
    if not t:
        return None
    return "".join(CONFUSION_TO_DIGIT.get(ch, ch) for ch in t)


def _merge_spaced_code_runs(text: str) -> Optional[str]:
    """Merge only spacing patterns that plausibly split one identifier.

    Examples: ``D 016`` / ``D 10 00`` / ``1 5 6 7`` are merged.  A phrase such as
    ``OFF D016`` is not merged into ``OFFD016``.
    """
    t = normalize_text(text).replace("|", "I")
    runs = re.findall(r"[A-Z0-9]+", t)
    if len(runs) < 2:
        return None
    digitish = set("0123456789OQILSBGZ")
    ok = False
    if all(r.isdigit() for r in runs):
        ok = True
    elif all(len(r) == 1 for r in runs):
        ok = True
    elif len(runs[0]) == 1 and runs[0].isalpha() and all(set(r) <= digitish for r in runs[1:]):
        ok = True
    if not ok:
        return None
    return clean_code_token("".join(runs))


def extract_code_candidates(text: str) -> list[str]:
    """Extract complete variable-length identifiers; never slide through substrings."""
    t = normalize_text(text).replace("|", "I")
    out: list[str] = []
    merged = _merge_spaced_code_runs(t)
    if merged:
        out.append(merged)
    for m in re.finditer(rf"[A-Z0-9]{{{CODE_MIN_LEN},{CODE_MAX_LEN}}}", t):
        c = clean_code_token(m.group(0))
        if c and c not in out:
            out.append(c)
    # If a spaced merge exists, discard its shorter suffix fragments (D016 vs 016).
    if merged:
        out = [c for c in out if c == merged or c not in merged]
    return out


def normalized_distance(a: str, b: str) -> int:
    """Levenshtein distance after OCR-confusion normalization.

    Variable-length IDs can lose or gain a glyph in OCR. The caller only accepts
    a unique distance-1 match.
    """
    def norm(s: str) -> str:
        exact = clean_code_token(s)
        if exact is None:
            exact = re.sub(r"[^A-Z0-9]", "", normalize_text(s))
        return "".join(CONFUSION_TO_DIGIT.get(ch, ch) for ch in exact)

    x, y = norm(a), norm(b)
    if x == y:
        return 0
    if not x or not y:
        return max(len(x), len(y))
    prev = list(range(len(y) + 1))
    for i, cx in enumerate(x, 1):
        cur = [i]
        for j, cy in enumerate(y, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (0 if cx == cy else 1)))
        prev = cur
    return prev[-1]


def open_image(path: Path) -> Image.Image:
    img = Image.open(path)
    return ImageOps.exif_transpose(img).convert("RGB")




def extract_red_code_line(image: Image.Image) -> tuple[Optional[Image.Image], dict]:
    """Extract the four red glyphs printed on the hanging number card.

    The user's production photos use a white card with a red border and red four-character
    identifier.  Generic OCR preprocessing treated the green/gray scene background as
    "ink", then shrank the whole ROI to recognition height.  The identifier therefore
    became tiny even though the ROI looked correct to a person.

    This routine uses HSV red segmentation and connected-component geometry to locate four
    similarly-sized, horizontally aligned glyphs.  It discards the long thin red border and
    returns a clean black-on-white text-line image that recognition models can read directly.
    """
    rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    h, w = rgb.shape[:2]
    meta = {"ok": False, "reason": "", "component_count": 0, "bbox": None}
    if h < 40 or w < 40:
        meta["reason"] = "image_too_small"
        return None, meta

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hh, ss, vv = cv2.split(hsv)
    # Red wraps around hue=0.  The saturation floor rejects the white card and most
    # green/gray equipment background while keeping compressed red JPEG strokes.
    # Include small, dark cards in full-resolution photos; use geometry to reject noise.
    mask = ((((hh <= 18) | (hh >= 162)) & (ss >= 52) & (vv >= 55)).astype(np.uint8) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    comps = []
    min_h = max(10, int(h * 0.015))
    max_h = max(min_h + 1, int(h * 0.42))
    min_w = max(3, int(w * 0.0015))
    max_w = max(min_w + 1, int(w * 0.25))
    min_area = max(18, int(w * h * 0.000012))

    for i in range(1, n):
        x, y, cw, ch, area = [int(v) for v in stats[i]]
        if not (min_h <= ch <= max_h and min_w <= cw <= max_w and area >= min_area):
            continue
        fill = area / max(1.0, float(cw * ch))
        if fill < 0.08:
            continue
        # Long border pieces are very wide relative to their height; a single glyph is not.
        if cw / max(1.0, ch) > 1.35:
            continue
        cx, cy = [float(v) for v in centroids[i]]
        comps.append((i, x, y, cw, ch, area, cx, cy, fill))

    # Extremely broad full-image searches can contain unrelated red objects. Keep the most
    # glyph-like components before the four-way geometry search so runtime stays bounded.
    if len(comps) > 28:
        comps = sorted(comps, key=lambda c: (c[4] * np.sqrt(max(1.0, c[5]))), reverse=True)[:28]
    meta["component_count"] = len(comps)
    if len(comps) < 4:
        meta["reason"] = "fewer_than_4_red_glyphs"
        return None, meta

    import itertools
    best = None
    for combo in itertools.combinations(comps, 4):
        combo = tuple(sorted(combo, key=lambda c: c[6]))
        heights = np.array([c[4] for c in combo], dtype=float)
        ycenters = np.array([c[7] for c in combo], dtype=float)
        xcenters = np.array([c[6] for c in combo], dtype=float)
        med_h = float(np.median(heights))
        if med_h <= 0:
            continue
        h_cv = float(np.std(heights) / med_h)
        y_spread = float(np.ptp(ycenters) / med_h)
        gaps = np.diff(xcenters)
        if np.any(gaps <= 0):
            continue
        gap_cv = float(np.std(gaps) / max(1e-6, float(np.mean(gaps))))
        span = float((xcenters[-1] - xcenters[0]) / med_h)
        # Correct four characters are large, similarly tall, nearly on one baseline and
        # regularly spaced. Border fragments score poorly on these terms.
        score = med_h - 38.0 * h_cv - 28.0 * y_spread - 10.0 * gap_cv
        if not (1.15 <= span <= 6.5):
            score -= 60.0
        if best is None or score > best[0]:
            best = (score, combo)

    if best is None:
        meta["reason"] = "no_aligned_four_glyph_group"
        return None, meta

    combo = best[1]
    selected = np.zeros_like(mask)
    for c in combo:
        selected[labels == c[0]] = 255

    x1 = min(c[1] for c in combo)
    y1 = min(c[2] for c in combo)
    x2 = max(c[1] + c[3] for c in combo)
    y2 = max(c[2] + c[4] for c in combo)
    char_h = max(1, y2 - y1)
    pad_x = int(char_h * 0.35)
    pad_y = int(char_h * 0.24)
    x1 = max(0, x1 - pad_x)
    x2 = min(w, x2 + pad_x)
    y1 = max(0, y1 - pad_y)
    y2 = min(h, y2 + pad_y)

    glyph_mask = selected[y1:y2, x1:x2]
    # Slight dilation restores thin JPEG-eroded stroke edges without joining neighboring digits.
    glyph_mask = cv2.dilate(glyph_mask, np.ones((2, 2), np.uint8), iterations=1)
    line = np.full((glyph_mask.shape[0], glyph_mask.shape[1], 3), 255, np.uint8)
    line[glyph_mask > 0] = 0

    # Normalize to a recognizer-friendly height but preserve aspect ratio.
    target_h = 128
    scale = target_h / max(1, line.shape[0])
    target_w = max(160, min(900, int(round(line.shape[1] * scale))))
    line = cv2.resize(line, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    line = cv2.copyMakeBorder(line, 12, 12, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    meta.update({
        "ok": True,
        "reason": "",
        "bbox": [int(x1), int(y1), int(x2), int(y2)],
        "score": float(best[0]),
    })
    return Image.fromarray(line), meta



def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Return four points in TL, TR, BR, BL order."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    out = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    out[0] = pts[np.argmin(sums)]
    out[2] = pts[np.argmax(sums)]
    out[1] = pts[np.argmin(diffs)]
    out[3] = pts[np.argmax(diffs)]
    return out


def _rectify_red_components(mask: np.ndarray, labels: np.ndarray, ids: list[int]) -> tuple[Optional[Image.Image], Optional[np.ndarray]]:
    """Rectify an arbitrarily rotated four-glyph red component group.

    Only the selected glyph pixels are retained.  The resulting black-on-white line is
    deliberately independent of the card's perspective/background, which makes tiny and
    tilted hanging tags much easier for the recognition-only model to read.
    """
    selected = np.zeros_like(mask)
    for cid in ids:
        selected[labels == cid] = 255
    ys, xs = np.where(selected > 0)
    if len(xs) < 20:
        return None, None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), angle = rect
    if rw < 2 or rh < 2:
        return None, None
    # Add generous vertical padding so ascenders/anti-aliased stroke edges survive.
    if rw >= rh:
        new_size = (rw * 1.18, rh * 1.62)
    else:
        new_size = (rw * 1.62, rh * 1.18)
    expanded = ((cx, cy), new_size, angle)
    box = cv2.boxPoints(expanded).astype(np.float32)
    src = _order_quad_points(box)
    width = int(max(np.linalg.norm(src[1]-src[0]), np.linalg.norm(src[2]-src[3])))
    height = int(max(np.linalg.norm(src[3]-src[0]), np.linalg.norm(src[2]-src[1])))
    width, height = max(width, 8), max(height, 8)
    dst = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(selected, M, (width, height), flags=cv2.INTER_NEAREST,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if warped.shape[0] > warped.shape[1]:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    # Restore thin JPEG-eroded edges but avoid joining neighbouring characters.
    warped = cv2.dilate(warped, np.ones((2,2), np.uint8), iterations=1)
    line = np.full((warped.shape[0], warped.shape[1], 3), 255, np.uint8)
    line[warped > 0] = 0
    target_h = 144
    scale = target_h / max(1, line.shape[0])
    target_w = int(max(220, min(1000, round(line.shape[1] * scale))))
    line = cv2.resize(line, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    line = cv2.copyMakeBorder(line, 16, 16, 24, 24, cv2.BORDER_CONSTANT, value=(255,255,255))
    return Image.fromarray(line), box


def find_rotated_red_code_candidates(
    image: Image.Image,
    max_candidates: int = 6,
    max_side: int = 1900,
) -> list[tuple[Image.Image, dict]]:
    """Locate tiny / tilted red D999 or 9999 labels without assuming a horizontal baseline.

    Key difference from the older locator: character centres are fitted to an arbitrary
    line using PCA, so labels rotated by tens of degrees are accepted.  The component-size
    floor is intentionally low because some uploaded production photos contain a tag that
    occupies well below 1% of the frame.
    """
    rgb0 = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    oh, ow = rgb0.shape[:2]
    if oh < 32 or ow < 32:
        return []
    scale = min(1.0, float(max_side) / float(max(oh, ow)))
    if scale < 1.0:
        rgb = cv2.resize(rgb0, (max(1, int(round(ow*scale))), max(1, int(round(oh*scale)))), interpolation=cv2.INTER_AREA)
    else:
        rgb = rgb0
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hh, ss, vv = cv2.split(hsv)
    # Strict HSV red + a red-dominance fallback for dim/faded JPEG strokes.
    r = rgb[:,:,0].astype(np.int16)
    g = rgb[:,:,1].astype(np.int16)
    b = rgb[:,:,2].astype(np.int16)
    hsv_red = (((hh <= 12) | (hh >= 168)) & (ss >= 48) & (vv >= 45))
    dom_red = ((r >= 65) & (r >= g + 24) & (r >= b + 20) & (r * 100 >= g * 118))
    mask = ((hsv_red | dom_red).astype(np.uint8) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2,2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2,2), np.uint8))

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    comps = []
    min_h = max(5, int(h * 0.0022))
    max_h = max(min_h + 1, int(h * 0.30))
    min_area = max(7, int(w * h * 4e-7))
    for i in range(1, n):
        x, y, cw, ch, area = [int(v) for v in stats[i]]
        if ch < min_h or ch > max_h or area < min_area:
            continue
        aspect = cw / max(1.0, float(ch))
        fill = area / max(1.0, float(cw * ch))
        # A printed 1 is very narrow; D/0/8 can be close to square.
        if not (0.055 <= aspect <= 1.20 and 0.045 <= fill <= 0.96):
            continue
        cx, cy = [float(v) for v in centroids[i]]
        comps.append((i, x, y, cw, ch, area, cx, cy, fill))

    # Keep runtime bounded on scenes containing warning labels / red paint.
    if len(comps) > 64:
        comps = sorted(comps, key=lambda c: c[5], reverse=True)[:64]
    if len(comps) < 4:
        return []

    centers = np.asarray([[c[6], c[7]] for c in comps], dtype=float)
    heights = np.asarray([c[4] for c in comps], dtype=float)
    results = []
    seen_groups: set[tuple[int, ...]] = set()
    C = len(comps)

    # Use component pairs to propose an arbitrary text-line direction.  This is O(N^2)
    # rather than testing all N-choose-4 combinations.
    for a in range(C):
        for bidx in range(a + 1, C):
            mh = (heights[a] + heights[bidx]) * 0.5
            if max(heights[a], heights[bidx]) / max(1.0, min(heights[a], heights[bidx])) > 1.75:
                continue
            vec = centers[bidx] - centers[a]
            dist = float(np.linalg.norm(vec))
            if dist < mh * 0.42 or dist > mh * 6.8:
                continue
            axis = vec / max(dist, 1e-6)
            perp_axis = np.array([-axis[1], axis[0]], dtype=float)
            z = centers - centers[a]
            proj = z @ axis
            perp = np.abs(z @ perp_axis)
            good = np.where(
                (perp <= mh * 0.50) &
                (proj >= -mh * 0.25) & (proj <= dist + mh * 0.25) &
                (heights >= mh * 0.54) & (heights <= mh * 1.78)
            )[0]
            if len(good) < 4 or len(good) > 12:
                continue
            ordered = good[np.argsort(proj[good])]
            # Most useful hypotheses are local groups of four.  Also allow skipping one
            # nuisance component (e.g. a red border fragment) inside a five-item window.
            groups = []
            # Four glyphs cover D999 / 9999; five glyphs cover the confirmed D1000 shape.
            for glen in (4, 5):
                if len(ordered) < glen:
                    continue
                for st in range(0, len(ordered) - glen + 1):
                    groups.append(tuple(int(x) for x in ordered[st:st+glen]))
                # For a 4-glyph hypothesis, allow one nuisance border fragment inside a
                # five-component local window.
                if glen == 4:
                    for st in range(0, len(ordered) - 4):
                        five = ordered[st:st+5]
                        for skip in range(1, 4):
                            groups.append(tuple(int(five[j]) for j in range(5) if j != skip))
            for inds in groups:
                key = tuple(sorted(inds))
                if key in seen_groups:
                    continue
                seen_groups.add(key)
                hh4 = heights[list(inds)]
                med_h = float(np.median(hh4))
                h_cv = float(np.std(hh4) / max(1e-6, med_h))
                pts = centers[list(inds)]
                ctr = pts.mean(axis=0)
                zz = pts - ctr
                cov = (zz.T @ zz) / float(len(inds))
                vals, vecs = np.linalg.eigh(cov)
                major = vecs[:, int(np.argmax(vals))]
                p = zz @ major
                q = zz @ np.array([-major[1], major[0]])
                order = np.argsort(p)
                ps = p[order]
                gaps = np.diff(ps)
                if np.any(gaps < med_h * 0.14):
                    continue
                span = float((ps[-1] - ps[0]) / max(1e-6, med_h))
                perp_rms = float(np.sqrt(np.mean(q*q)) / max(1e-6, med_h))
                gap_cv = float(np.std(gaps) / max(1e-6, float(np.mean(gaps))))
                if not (1.25 <= span <= (7.5 if len(inds) == 5 else 6.2)):
                    continue
                if h_cv > 0.40 or perp_rms > 0.46 or gap_cv > 0.80:
                    continue
                fill = float(np.mean([comps[i][8] for i in inds]))
                score = (
                    3.25 - 2.0*h_cv - 2.8*perp_rms - 1.15*gap_cv
                    - 0.34*abs(span - (4.0 if len(inds) == 5 else 3.0)) + 0.30*fill
                )
                results.append((score, inds))

    results.sort(reverse=True, key=lambda x: x[0])
    out: list[tuple[Image.Image, dict]] = []
    accepted_sets: list[set[int]] = []
    for score, inds in results:
        ids = {comps[i][0] for i in inds}
        if any(len(ids & old) >= 3 for old in accepted_sets):
            continue
        line, box = _rectify_red_components(mask, labels, list(ids))
        if line is None or box is None:
            continue
        accepted_sets.append(ids)
        poly = (box / max(scale, 1e-9)).tolist()
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        out.append((line, {
            "score": float(score),
            "polygon": [[float(x), float(y)] for x, y in poly],
            "bbox": [int(max(0, min(xs))), int(max(0, min(ys))), int(min(ow, max(xs))), int(min(oh, max(ys)))],
            "component_count": len(comps),
            "mode": "rotated_red_glyphs",
        }))
        if len(out) >= max_candidates:
            break
    return out


def iter_overlapping_search_tiles(image: Image.Image) -> list[tuple[Image.Image, tuple[int, int]]]:
    """Return four overlapping quadrants for small-tag fallback detection."""
    w, h = image.size
    if w < 900 and h < 900:
        return []
    overlap = 0.18
    tw = int(round(w * (0.5 + overlap/2)))
    th = int(round(h * (0.5 + overlap/2)))
    xs = [0, max(0, w - tw)]
    ys = [0, max(0, h - th)]
    out = []
    for y in ys:
        for x in xs:
            out.append((image.crop((x, y, min(w, x+tw), min(h, y+th))), (x, y)))
    return out

def _trim_to_ink(gray: np.ndarray, pad: int = 8) -> np.ndarray:
    """Trim mostly blank margins while keeping a small safety border."""
    if gray.size == 0:
        return gray
    # Use a permissive threshold so thin pencil strokes remain foreground.
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(inv > 0)
    if len(xs) < 10:
        return gray
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(gray.shape[1], int(xs.max()) + pad + 1)
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(gray.shape[0], int(ys.max()) + pad + 1)
    return gray[y1:y2, x1:x2]


def make_line_variants(image: Image.Image) -> list[Image.Image]:
    """
    Build two robust single-line variants.

    The recognizer receives a line image directly, so no text detector is involved.
    """
    rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    gray = _trim_to_ink(gray, pad=10)
    if gray.size == 0:
        gray = np.full((48, 160), 255, np.uint8)

    # Scale handwriting to a stable height. Small handwritten strokes are otherwise
    # aggressively downsampled by OCR preprocessors.
    target_h = 96
    scale = target_h / max(1, gray.shape[0])
    new_w = int(max(64, min(1200, gray.shape[1] * scale)))
    gray_big = cv2.resize(gray, (new_w, target_h), interpolation=cv2.INTER_CUBIC)
    gray_big = cv2.copyMakeBorder(gray_big, 14, 14, 24, 24, cv2.BORDER_CONSTANT, value=255)

    # Variant A: grayscale + local contrast.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    a = clahe.apply(gray_big)
    a = cv2.GaussianBlur(a, (3, 3), 0)

    # Variant B: adaptive binary. Useful for faint or unevenly illuminated pen strokes.
    b = cv2.adaptiveThreshold(
        gray_big, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 13
    )
    # Remove tiny isolated specks without eroding the digits.
    kernel = np.ones((2, 2), np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, kernel)

    return [Image.fromarray(a).convert("RGB"), Image.fromarray(b).convert("RGB")]













def flexible_code_candidates(text: str) -> list[str]:
    """Recognition-only extraction checked later against the trusted mapping whitelist.

    The complete OCR token is preserved.  Longer IDs such as D1000 or 123456 are never
    reduced to 4-character windows.
    """
    return extract_code_candidates(text)


def crop_normalized_roi(image: Image.Image, roi: Optional[tuple[float, float, float, float]]) -> Image.Image:
    """Crop a normalized (x1,y1,x2,y2) ROI safely."""
    if not roi:
        return image
    x1, y1, x2, y2 = roi
    x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
    y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
    w, h = image.size
    left = max(0, min(w - 1, int(round(x1 * w))))
    top = max(0, min(h - 1, int(round(y1 * h))))
    right = max(left + 1, min(w, int(round(x2 * w))))
    bottom = max(top + 1, min(h, int(round(y2 * h))))
    return image.crop((left, top, right, bottom))


def image_is_line_like(image: Image.Image) -> bool:
    w, h = image.size
    if w <= 0 or h <= 0:
        return False
    ratio = w / h
    return ratio >= 1.4 or max(w, h) <= 1200


























def find_white_card_candidates(image: Image.Image, max_cards: int = 4) -> list[tuple[Image.Image, tuple[int,int,int,int], float]]:
    """Fast OpenCV proposal stage for the white hanging number cards.

    It intentionally avoids a deep text detector.  Candidate bright/low-saturation
    rectangles are scored by area, aspect ratio and rectangularity; the existing red-glyph
    extractor then verifies whether the crop actually contains a four-character red code.
    """
    rgb0 = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    oh, ow = rgb0.shape[:2]
    if oh < 40 or ow < 40:
        return []
    scale = min(1.0, 1400.0 / max(oh, ow))
    if scale < 1.0:
        rgb = cv2.resize(rgb0, (int(round(ow*scale)), int(round(oh*scale))), interpolation=cv2.INTER_AREA)
    else:
        rgb = rgb0
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hh, ss, vv = cv2.split(hsv)
    mask = (((ss < 95) & (vv > 145)).astype(np.uint8) * 255)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(9,9)), iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT,(5,5)), iterations=1)
    contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cand=[]
    img_area=float(w*h)
    for c in contours:
        x,y,cw,ch = cv2.boundingRect(c)
        area=cw*ch
        if area < img_area*0.004 or area > img_area*0.65:
            continue
        aspect=cw/max(1.0,ch)
        if not (1.05 <= aspect <= 2.8):
            continue
        cnt_area=max(1.0,cv2.contourArea(c))
        rectangularity=cnt_area/max(1.0,area)
        if rectangularity < 0.48:
            continue
        # Prefer medium/large horizontal cards; do not hard-code scene position.
        score = min(2.0, area/img_area*18.0) + max(0.0, 1.0-abs(aspect-1.55)/1.5) + rectangularity
        cand.append((score,(x,y,x+cw,y+ch)))
    cand.sort(reverse=True, key=lambda z:z[0])
    out=[]
    inv=1.0/scale
    for score,(x1,y1,x2,y2) in cand[:max_cards*3]:
        X1=max(0,int(round(x1*inv))); Y1=max(0,int(round(y1*inv)))
        X2=min(ow,int(round(x2*inv))); Y2=min(oh,int(round(y2*inv)))
        if X2-X1<40 or Y2-Y1<30:
            continue
        crop=Image.fromarray(rgb0[Y1:Y2,X1:X2])
        out.append((crop,(X1,Y1,X2,Y2),float(score)))
        if len(out)>=max_cards:
            break
    return out







class RequirementMapping:
    def __init__(self):
        self.rows: list[MappingRow] = []
        self.group_to_codes: dict[str, set[str]] = defaultdict(set)
        self.code_to_groups: dict[str, set[str]] = defaultdict(set)
        # Canonical OCR alias -> exact user-supplied codes.  This preserves an authoritative
        # manual CSV literally (e.g. DI51) while still allowing OCR-confusion matching.
        self.alias_to_codes: dict[str, set[str]] = defaultdict(set)

    def rebuild_indexes(self):
        self.group_to_codes = defaultdict(set)
        self.code_to_groups = defaultdict(set)
        self.alias_to_codes = defaultdict(set)
        for row in self.rows:
            if str(row.enabled).strip().upper() not in {"Y", "YES", "1", "TRUE", "是"}:
                continue
            if not row.group or not row.code:
                continue
            self.group_to_codes[row.group].add(row.code)
            self.code_to_groups[row.code].add(row.group)
            alias = canonicalize_code(row.code)
            if alias:
                self.alias_to_codes[alias].add(row.code)

    def save_csv(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["group", "code", "source_file", "raw_text", "confidence", "enabled"])
            writer.writeheader()
            for row in sorted(self.rows, key=lambda r: (r.group, r.code, r.source_file)):
                d = asdict(row)
                d["confidence"] = f"{row.confidence:.4f}"
                writer.writerow(d)

    @classmethod
    def load_csv(cls, path: Path) -> "RequirementMapping":
        obj = cls()
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                group = str(r.get("group", "")).strip()
                if group.isdigit():
                    group = group.zfill(3)
                # Manual CSV is treated as source-of-truth: preserve the user's exact
                # alphanumeric code instead of silently rewriting it.  OCR aliases are built
                # separately in rebuild_indexes().
                code = clean_code_token(str(r.get("code", "")).strip())
                if not group or not code:
                    continue
                try:
                    conf = float(r.get("confidence") or 0.0)
                except Exception:
                    conf = 0.0
                obj.rows.append(MappingRow(
                    group=group,
                    code=code,
                    source_file=str(r.get("source_file", "")),
                    raw_text=str(r.get("raw_text", "")),
                    confidence=conf,
                    enabled=str(r.get("enabled", "Y")),
                ))
        obj.rebuild_indexes()
        return obj

    def save_json(self, path: Path):
        self.rebuild_indexes()
        data = {
            "groups": {g: sorted(codes) for g, codes in sorted(self.group_to_codes.items())},
            "conflicts": {c: sorted(gs) for c, gs in self.code_to_groups.items() if len(gs) > 1},
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")



class PhotoAnalyzer:
    def __init__(self, ocr: PaddleOCREngine, rapid: RapidOCREngine, logger,
                 photo_roi: Optional[tuple[float, float, float, float]] = None,
                 auto_locate: bool = True):
        self.ocr = ocr
        self.rapid = rapid
        self.logger = logger
        self.photo_roi = photo_roi
        self.auto_locate = auto_locate

    @staticmethod
    def _match_candidates(
        candidate_rows: list[tuple[str, float, str]],
        mapping: RequirementMapping,
        fuzzy_enabled: bool = True,
    ) -> tuple[str, str, float, str, str]:
        """Return code, group, score, status, matched_by."""
        if not candidate_rows:
            return "", "", 0.0, "未识别编号", ""

        # Highest confidence first.
        candidate_rows = sorted(candidate_rows, key=lambda x: x[1], reverse=True)
        exact_matches: list[tuple[str, str, float]] = []
        for code, score, _raw in candidate_rows:
            groups = mapping.code_to_groups.get(code, set())
            for group in groups:
                exact_matches.append((code, group, score))

        if exact_matches:
            groups = {g for _, g, _ in exact_matches}
            if len(groups) == 1:
                best = max(exact_matches, key=lambda x: x[2])
                return best[0], best[1], best[2], "已匹配", "精确匹配"
            return " / ".join(sorted({c for c, _, _ in exact_matches})), " / ".join(sorted(groups)), max(x[2] for x in exact_matches), "编号冲突", "精确匹配"

        # The authoritative manual CSV may intentionally contain a glyph such as I rather
        # than digit 1.  OCR canonicalization can still resolve to it without changing the
        # stored source value.
        alias_hits: list[tuple[str, str, float]] = []
        for seen, score, _raw in candidate_rows:
            alias_key = canonicalize_code(seen)
            originals = mapping.alias_to_codes.get(alias_key, set()) if alias_key else set()
            for original in originals:
                for group in mapping.code_to_groups.get(original, set()):
                    alias_hits.append((original, group, score))
        if alias_hits:
            groups = {g for _, g, _ in alias_hits}
            codes = {c for c, _, _ in alias_hits}
            if len(groups) == 1 and len(codes) == 1:
                best = max(alias_hits, key=lambda x: x[2])
                return best[0], best[1], best[2], "已匹配", "人工CSV等价字符匹配"
            return " / ".join(sorted(codes)), " / ".join(sorted(groups)), max(x[2] for x in alias_hits), "编号冲突", "人工CSV等价字符匹配"

        if fuzzy_enabled:
            known_codes = list(mapping.code_to_groups.keys())
            fuzzy_hits: list[tuple[str, str, float, int]] = []
            for seen, score, _raw in candidate_rows:
                if score < 0.25:
                    continue
                distances = [(normalized_distance(seen, known), known) for known in known_codes]
                if not distances:
                    continue
                best_dist = min(d for d, _ in distances)
                if best_dist > 1:
                    continue
                best_codes = [known for d, known in distances if d == best_dist]
                # Fuzzy correction is only safe if it resolves to one known code.
                if len(best_codes) != 1:
                    continue
                known = best_codes[0]
                for group in mapping.code_to_groups.get(known, set()):
                    fuzzy_hits.append((known, group, score, best_dist))

            if fuzzy_hits:
                groups = {g for _, g, _, _ in fuzzy_hits}
                knowns = {c for c, _, _, _ in fuzzy_hits}
                if len(groups) == 1 and len(knowns) == 1:
                    best = max(fuzzy_hits, key=lambda x: x[2])
                    return best[0], best[1], best[2], "已匹配", "OCR纠错匹配"
                return " / ".join(sorted(knowns)), " / ".join(sorted(groups)), max(x[2] for x in fuzzy_hits), "编号冲突", "OCR纠错匹配"

        # OCR found something code-like, but it is not present in the requirement map.
        best = candidate_rows[0]
        return best[0], "", best[1], "编号不在要求中", ""

    @staticmethod
    def _padded_box(image: Image.Image, box: tuple[int, int, int, int], pad_frac: float = 0.22) -> Image.Image:
        x1, y1, x2, y2 = box
        w, h = image.size
        bh = max(1, y2 - y1)
        bw = max(1, x2 - x1)
        px = int(max(6, bh * pad_frac))
        py = int(max(4, bh * pad_frac * 0.45))
        return image.crop((max(0, x1-px), max(0, y1-py), min(w, x2+px), min(h, y2+py)))

    def _recognize_isolated_line(self, crop: Image.Image) -> list[tuple[str, float, str]]:
        rows: list[tuple[str, float, str]] = []
        try:
            for raw, score, src in self.rapid.recognize_line(crop):
                for c in flexible_code_candidates(raw):
                    rows.append((c, float(score), raw))
        except Exception:
            pass
        try:
            for raw, score, src in self.ocr.recognize_line_ensemble(crop):
                for c in flexible_code_candidates(raw):
                    rows.append((c, float(score), raw))
        except Exception:
            pass
        return rows

    def _auto_locate_by_text_detection(
        self, image: Image.Image, mapping: RequirementMapping
    ) -> tuple[Optional[PhotoResult], list[tuple[str, float, str]], str]:
        """Use PP-OCRv6 text detection to propose number boxes, then whitelist-recognize them.

        This is a fallback after the dedicated red-glyph locator. It makes manual ROI optional
        even when card color/lighting changes, because the detector only needs to localize a
        text line; the final decision still comes from the requirement mapping whitelist.
        """
        all_candidates: list[tuple[str, float, str]] = []
        diagnostics = []
        boxes = self.ocr.detect_text_regions(image, max_regions=14)
        for idx, (box, det_score) in enumerate(boxes, 1):
            crop = self._padded_box(image, box)
            # Avoid feeding giant near-square scene crops to a text-line recognizer.
            cw, ch = crop.size
            if ch <= 0 or cw / ch < 1.05:
                continue
            local = self._recognize_isolated_line(crop)
            if local:
                # Detection confidence is secondary; recognition confidence remains primary.
                boosted = [(c, min(0.9999, 0.92*s + 0.08*float(det_score)), raw) for c,s,raw in local]
                all_candidates.extend(boosted)
                code, group, conf, status, matched_by = self._match_candidates(boosted, mapping)
                if status == "已匹配":
                    return PhotoResult(
                        source="", filename="", recognized_code=code,
                        all_candidates="; ".join(dict.fromkeys(c for c,_,_ in all_candidates)),
                        group=group, confidence=conf, status=status,
                        matched_by="自动定位/PP-OCRv6检测/" + (matched_by or "匹配"),
                        error="",
                    ), all_candidates, ""
            diagnostics.append(f"box{idx}:{box}@{det_score:.2f}")
        return None, all_candidates, "; ".join(diagnostics[:8])

    def analyze_one(self, path: Path, mapping: RequirementMapping, min_conf: float) -> PhotoResult:
        try:
            image = open_image(path)
        except Exception as exc:
            return PhotoResult(source=str(path), filename=path.name, recognized_code="", all_candidates="",
                               group="", confidence=0.0, status="识别错误", matched_by="",
                               error=f"打开图片失败：{type(exc).__name__}: {exc}")

        work_image = crop_normalized_roi(image, self.photo_roi)
        candidates: list[tuple[str,float,str]]=[]
        errors=[]

        def finish_from_lines(lines: list[Image.Image], prefix: str, paddle_limit: int = 3) -> Optional[PhotoResult]:
            """Recognition cascade for already isolated candidate number lines.

            RapidOCR is tried on all candidates first.  Paddle recognition runs only on a
            small number of the best candidates, keeping the small-target fallback much
            faster than a full-image text detector.
            """
            if not lines:
                return None
            local: list[tuple[str,float,str]] = []
            rapid_min = max(0.16, float(min_conf) * 0.55)
            # A rectified line can be 180 degrees reversed depending on PCA/minAreaRect.
            orientations: list[tuple[Image.Image, str]] = []
            for idx, line in enumerate(lines):
                orientations.append((line, f"c{idx+1}/0"))
                orientations.append((line.rotate(180, expand=False), f"c{idx+1}/180"))

            for line, tag in orientations:
                try:
                    for raw, score, _src in self.rapid.recognize_line(line):
                        if float(score) < rapid_min:
                            continue
                        for c in flexible_code_candidates(raw):
                            row = (c, float(score), raw)
                            local.append(row)
                            candidates.append(row)
                    code, group, conf, status, matched_by = self._match_candidates(local, mapping)
                    if status == "已匹配":
                        return PhotoResult(
                            source=str(path), filename=path.name, recognized_code=code,
                            all_candidates="; ".join(dict.fromkeys(c for c,_,_ in candidates)),
                            group=group, confidence=conf, status=status,
                            matched_by=prefix+"/RapidOCR/"+(matched_by or "匹配"),
                            error=" | ".join(errors),
                        )
                except Exception as exc:
                    errors.append(f"{prefix}/RapidOCR:{type(exc).__name__}:{exc}")

            # Paddle only for the strongest few geometric candidates (both 0/180).
            batch = orientations[:max(2, min(len(orientations), paddle_limit * 2))]
            if batch:
                try:
                    imgs = [im for im, _ in batch]
                    recs = self.ocr.recognize_lines(
                        imgs, model_name="en_PP-OCRv5_mobile_rec", batch_size=len(imgs)
                    )
                    padd: list[tuple[str,float,str]] = []
                    for (raw, score), (_im, tag) in zip(recs, batch):
                        if float(score) < max(0.14, float(min_conf) * 0.45):
                            continue
                        for c in flexible_code_candidates(raw):
                            row = (c, float(score), raw)
                            padd.append(row)
                            candidates.append(row)
                    merged = local + padd
                    code, group, conf, status, matched_by = self._match_candidates(merged, mapping)
                    if status == "已匹配":
                        return PhotoResult(
                            source=str(path), filename=path.name, recognized_code=code,
                            all_candidates="; ".join(dict.fromkeys(c for c,_,_ in candidates)),
                            group=group, confidence=conf, status=status,
                            matched_by=prefix+"/PaddleRec/"+(matched_by or "匹配"),
                            error=" | ".join(errors),
                        )
                except Exception as exc:
                    errors.append(f"{prefix}/PaddleRec:{type(exc).__name__}:{exc}")
            return None

        # A. Global arbitrary-angle red-glyph search.  This no longer assumes that the
        # identifier is horizontal, and its minimum component size is suitable for tags
        # occupying well below 1% of a 12 MP frame.
        try:
            red_candidates = find_rotated_red_code_candidates(work_image, max_candidates=6, max_side=1900)
            done = finish_from_lines([line for line, _meta in red_candidates], "全图红字旋转定位", paddle_limit=3)
            if done is not None:
                return done
        except Exception as exc:
            errors.append(f"全图红字旋转定位:{type(exc).__name__}:{exc}")

        # B. Small-target fallback: split the search image into four overlapping tiles.
        # Each tile is analysed at higher effective resolution, so a tiny hanging card is
        # not destroyed by downscaling the entire 12 MP frame.  This stage only runs after
        # the cheap global pass failed to match the trusted whitelist.
        if self.auto_locate:
            try:
                tile_lines: list[Image.Image] = []
                for tile, (_ox, _oy) in iter_overlapping_search_tiles(work_image):
                    found = find_rotated_red_code_candidates(tile, max_candidates=3, max_side=1750)
                    tile_lines.extend(line for line, _meta in found)
                    if len(tile_lines) >= 8:
                        break
                done = finish_from_lines(tile_lines[:8], "分块放大小目标定位", paddle_limit=4)
                if done is not None:
                    return done
            except Exception as exc:
                errors.append(f"分块小目标定位:{type(exc).__name__}:{exc}")

        # C. White-card proposal is retained as a cheap fallback when red characters are
        # partially faded/occluded.  Inside each proposed card we use the *rotated* glyph
        # locator rather than the old horizontal-only routine.
        if self.auto_locate:
            try:
                card_lines: list[Image.Image] = []
                for card, box, score in find_white_card_candidates(work_image, max_cards=5):
                    found = find_rotated_red_code_candidates(card, max_candidates=3, max_side=1600)
                    card_lines.extend(line for line, _meta in found)
                done = finish_from_lines(card_lines[:8], "白牌候选+旋转红字", paddle_limit=3)
                if done is not None:
                    return done
            except Exception as exc:
                errors.append(f"白牌自动框定:{type(exc).__name__}:{exc}")

        # D. Manual ROI remains a strong fallback for unusual categories. Since the user has
        # already narrowed the search area, recognition-only is sufficient; do not run a
        # full-image detector.
        if self.photo_roi is not None:
            try:
                local=[]
                # RapidOCR on the ROI itself first.
                for raw,score,_src in self.rapid.recognize_line(work_image):
                    for c in flexible_code_candidates(raw):
                        local.append((c,float(score),raw))
                # One Paddle model, two lightweight variants at most.
                recs=self.ocr.recognize_lines(make_line_variants(work_image), model_name="en_PP-OCRv5_mobile_rec", batch_size=2)
                for raw,score in recs:
                    for c in flexible_code_candidates(raw):
                        local.append((c,float(score),raw))
                candidates.extend(local)
                code,group,conf,status,matched_by=self._match_candidates(local,mapping)
                if status=="已匹配":
                    return PhotoResult(source=str(path),filename=path.name,recognized_code=code,
                        all_candidates="; ".join(dict.fromkeys(c for c,_,_ in candidates)),group=group,
                        confidence=conf,status=status,matched_by="人工搜索范围/"+(matched_by or "匹配"),
                        error=" | ".join(errors))
            except Exception as exc:
                errors.append(f"人工ROI直读:{type(exc).__name__}:{exc}")

        code,group,conf,status,matched_by=self._match_candidates(candidates,mapping)
        return PhotoResult(source=str(path),filename=path.name,recognized_code=code,
            all_candidates="; ".join(dict.fromkeys(c for c,_,_ in candidates)),group=group,
            confidence=conf,status=status,matched_by=matched_by,error=" | ".join(errors))


def scan_photo_files(input_dir: Path, output_dir: Optional[Path] = None) -> list[Path]:
    files = []
    out_resolved = None
    if output_dir:
        try:
            out_resolved = output_dir.resolve()
        except Exception:
            pass
    for p in input_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTS:
            continue
        if out_resolved is not None:
            try:
                if out_resolved == p.resolve() or out_resolved in p.resolve().parents:
                    continue
            except Exception:
                pass
        files.append(p)
    return sorted(files)


def unique_destination(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    i = 2
    while True:
        candidate = path.with_name(f"{stem}_{i}{suffix}")
        if not candidate.exists():
            return candidate
        i += 1


def destination_for_result(output_root: Path, result: PhotoResult) -> Path:
    if result.status == "已匹配" and re.fullmatch(r"\d{3}", result.group or ""):
        folder = output_root / result.group
    elif result.status == "编号冲突":
        folder = output_root / "待人工确认" / "编号冲突"
    elif result.status == "编号不在要求中":
        folder = output_root / "待人工确认" / "编号不在要求中"
    elif result.status == "识别错误":
        folder = output_root / "待人工确认" / "识别错误"
    else:
        folder = output_root / "待人工确认" / "未识别编号"
    return unique_destination(folder / result.filename)


def write_results_csv(path: Path, results: list[PhotoResult]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["source", "filename", "recognized_code", "all_candidates", "group", "confidence", "status", "matched_by", "destination", "error"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            row = asdict(r)
            row["confidence"] = f"{r.confidence:.4f}"
            writer.writerow(row)



class App(BaseWindow):
    def __init__(self):
        if BOOTSTRAP_AVAILABLE:
            super().__init__(themename="flatly")
        else:
            super().__init__()
        self.title(f"{APP_NAME} v{APP_VERSION}")
        self.geometry("1280x860")
        self.minsize(1080, 720)

        self.event_queue: queue.Queue = queue.Queue()
        self.worker: Optional[threading.Thread] = None
        self.mapping = RequirementMapping()
        self.results: list[PhotoResult] = []
        self.photo_roi: Optional[tuple[float, float, float, float]] = None
        self.ocr = PaddleOCREngine(self.log)
        self.rapid = RapidOCREngine(self.log)

        self.manual_csv_var = tk.StringVar()
        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.conf_var = tk.DoubleVar(value=0.28)
        self.mode_var = tk.StringVar(value="copy")
        self.auto_locate_var = tk.BooleanVar(value=True)
        # Runtime UI language. Recognition logic and CSV schema are language-independent.
        self.language_code = "zh"
        self.language_var = tk.StringVar(value="中文")

        self.status_var = tk.StringVar(value="请先导入人工核查过的分类 CSV，然后选择照片目录。")
        self.mapping_source_var = tk.StringVar(value="未加载分类准则")
        self.roi_status_var = tk.StringVar(value="自动定位已开启 · 未限定人工搜索范围")
        self.group_count_var = tk.StringVar(value="0")
        self.code_count_var = tk.StringVar(value="0")
        self.conflict_count_var = tk.StringVar(value="0")
        self.matched_count_var = tk.StringVar(value="0")

        app_dir = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
        for name in ("待分类照片", "待分类", "照片", "Photos", "Input"):
            cand = app_dir / name
            if cand.is_dir():
                self.input_var.set(str(cand))
                self.output_var.set(str(app_dir / "分类结果"))
                break

        self._build_ui()
        self.title(f"{self.tr('AI 编号照片分类器')} v{APP_VERSION}")
        self.status_var.set(self.tr("请先导入人工核查过的分类 CSV，然后选择照片目录。"))
        self.mapping_source_var.set(self.tr("未加载分类准则"))
        self.roi_status_var.set(self._roi_status_text())
        self.log(
            f"程序版本：v{APP_VERSION}；已移除自动解析要求图片。分类准则仅来自用户人工核查 CSV；"
            "保留冲突检测、小目标/倾斜红色编号定位、RapidOCR + PaddleOCR 识别链路。"
        )
        self.after(100, self._drain_events)

    # ---------- Language and UI helpers ----------
    def tr(self, text: str, **kwargs) -> str:
        """Translate a visible UI string while leaving internal workflow values unchanged."""
        template = EN_UI.get(text, text) if self.language_code == "en" else text
        try:
            return template.format(**kwargs)
        except Exception:
            return template

    def _display_status(self, status: str) -> str:
        """Translate a status only for display; stored CSV/status values remain stable."""
        return STATUS_EN.get(status, status) if self.language_code == "en" else status

    def _on_language_change(self, _event=None):
        """Switch the interface language without restarting the application."""
        requested = "en" if self.language_var.get() == "English" else "zh"
        if requested == self.language_code:
            return
        if self.worker and self.worker.is_alive():
            messagebox.showinfo(self.tr("正在运行"), self.tr("当前任务尚未完成。"))
            self.language_var.set("English" if self.language_code == "en" else "中文")
            return
        self.language_code = requested
        log_snapshot = ""
        if hasattr(self, "log_text"):
            try:
                log_snapshot = self.log_text.get("1.0", "end-1c")
            except Exception:
                pass
        if hasattr(self, "_ui_root") and self._ui_root.winfo_exists():
            self._ui_root.destroy()
        self._build_ui()
        self._refresh_mapping_tree()
        self._refresh_photo_tree()
        if log_snapshot:
            self.log_text.insert("end", log_snapshot + "\n")
            self.log_text.see("end")
        self.title(f"{self.tr('AI 编号照片分类器')} v{APP_VERSION}")
        if self.mapping.group_to_codes:
            self.mapping_source_var.set(("Loaded: " if self.language_code == "en" else "已加载：") + Path(self.manual_csv_var.get()).name)
            self.status_var.set(self.tr("分类准则已加载。可以直接分析照片，或使用“一键分析并分类”。"))
        else:
            self.mapping_source_var.set(self.tr("未加载分类准则"))
            self.status_var.set(self.tr("请先导入人工核查过的分类 CSV，然后选择照片目录。"))
        self.roi_status_var.set(self._roi_status_text())

    def _roi_status_text(self) -> str:
        """Return a localized description of the current manual ROI state."""
        if self.photo_roi is None:
            return self.tr("自动定位已开启 · 未限定人工搜索范围")
        x1, y1, x2, y2 = self.photo_roi
        if self.language_code == "en":
            return f"Auto-location enabled · region x {x1:.3f}–{x2:.3f}, y {y1:.3f}–{y2:.3f}"
        return f"自动定位已开启 · 搜索范围 x {x1:.3f}–{x2:.3f}, y {y1:.3f}–{y2:.3f}"

    # ---------- UI helpers ----------
    def _button(self, parent, *, bootstyle=None, **kwargs):
        if BOOTSTRAP_AVAILABLE and bootstyle:
            kwargs["bootstyle"] = bootstyle
        return ttk.Button(parent, **kwargs)

    def _check(self, parent, *, bootstyle=None, **kwargs):
        if BOOTSTRAP_AVAILABLE and bootstyle:
            kwargs["bootstyle"] = bootstyle
        return ttk.Checkbutton(parent, **kwargs)

    def _build_ui(self):
        """Build the modern bilingual user interface.

        Apply card spacing through the layout manager.
        """
        style = ttk.Style()
        try:
            style.configure("Title.TLabel", font=("Microsoft YaHei UI", 20, "bold"))
            style.configure("Subtitle.TLabel", font=("Microsoft YaHei UI", 10))
            style.configure("Section.TLabel", font=("Microsoft YaHei UI", 11, "bold"))
            style.configure("Metric.TLabel", font=("Segoe UI", 22, "bold"))
            style.configure("MetricCaption.TLabel", font=("Microsoft YaHei UI", 9))
            style.configure("Treeview", rowheight=28, font=("Microsoft YaHei UI", 9))
            style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 9, "bold"))
        except Exception:
            pass

        self._ui_root = ttk.Frame(self, padding=(18, 14))
        outer = self._ui_root
        outer.pack(fill="both", expand=True)

        # Header and language selector.
        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 12))
        left = ttk.Frame(header)
        left.pack(side="left", fill="x", expand=True)
        ttk.Label(left, text=self.tr("AI 编号照片分类器"), style="Title.TLabel").pack(anchor="w")
        ttk.Label(left, text=self.tr("人工核查 CSV 驱动 · 小目标 / 倾斜红色编号自动定位 · 冲突安全检查"), style="Subtitle.TLabel").pack(anchor="w", pady=(3, 0))
        lang_frame = ttk.Frame(header)
        lang_frame.pack(side="right", padx=(10, 0))
        ttk.Label(lang_frame, text=self.tr("语言")).pack(side="left", padx=(0, 5))
        lang_combo = ttk.Combobox(lang_frame, textvariable=self.language_var, values=("中文", "English"), state="readonly", width=9)
        lang_combo.pack(side="left")
        lang_combo.bind("<<ComboboxSelected>>", self._on_language_change)
        ttk.Label(header, text=f"  v{APP_VERSION}  ").pack(side="right", padx=(8, 0))

        # Task input card. Do not pass padding= to LabelFrame.
        source = ttk.LabelFrame(outer, text=f" {self.tr('任务输入')} ")
        source.pack(fill="x", pady=(0, 10))
        source.columnconfigure(1, weight=1)
        pad = {"padx": 10, "pady": 7}
        ttk.Label(source, text=self.tr("分类准则 CSV"), style="Section.TLabel").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(source, textvariable=self.manual_csv_var).grid(row=0, column=1, sticky="ew", **pad)
        self._button(source, text=self.tr("选择并导入"), command=self._choose_manual_csv, bootstyle="primary").grid(row=0, column=2, **pad)
        self._button(source, text=self.tr("生成模板"), command=self._create_csv_template, bootstyle="secondary-outline").grid(row=0, column=3, **pad)
        ttk.Label(source, text=self.tr("待分类照片"), style="Section.TLabel").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(source, textvariable=self.input_var).grid(row=1, column=1, sticky="ew", **pad)
        self._button(source, text=self.tr("选择目录"), command=self._choose_input, bootstyle="secondary-outline").grid(row=1, column=2, **pad)
        ttk.Label(source, text=self.tr("输出目录"), style="Section.TLabel").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(source, textvariable=self.output_var).grid(row=2, column=1, sticky="ew", **pad)
        self._button(source, text=self.tr("选择目录"), command=self._choose_output, bootstyle="secondary-outline").grid(row=2, column=2, **pad)
        self._button(source, text=self.tr("打开输出"), command=self._open_output, bootstyle="secondary-outline").grid(row=2, column=3, **pad)
        ttk.Label(source, textvariable=self.mapping_source_var).grid(row=3, column=1, columnspan=3, sticky="w", padx=10, pady=(0, 8))

        # Summary metrics.
        metrics = ttk.Frame(outer)
        metrics.pack(fill="x", pady=(0, 10))
        for i in range(4):
            metrics.columnconfigure(i, weight=1)
        self._metric_card(metrics, 0, self.tr("分类组"), self.group_count_var)
        self._metric_card(metrics, 1, self.tr("有效编号"), self.code_count_var)
        self._metric_card(metrics, 2, self.tr("冲突编号"), self.conflict_count_var)
        self._metric_card(metrics, 3, self.tr("本次可分类"), self.matched_count_var)

        # Recognition and file-operation settings.
        settings = ttk.LabelFrame(outer, text=f" {self.tr('识别与整理设置')} ")
        settings.pack(fill="x", pady=(0, 10))
        ttk.Label(settings, text=self.tr("OCR 最低置信度")).grid(row=0, column=0, sticky="w", padx=10, pady=7)
        ttk.Spinbox(settings, from_=0.10, to=0.90, increment=0.02, textvariable=self.conf_var, width=8).grid(row=0, column=1, sticky="w", padx=6, pady=7)
        ttk.Radiobutton(settings, text=self.tr("复制原图（推荐）"), variable=self.mode_var, value="copy").grid(row=0, column=2, padx=10, pady=7)
        ttk.Radiobutton(settings, text=self.tr("移动原图"), variable=self.mode_var, value="move").grid(row=0, column=3, padx=10, pady=7)
        self._check(settings, text=self.tr("自动定位小号 / 倾斜红色编号"), variable=self.auto_locate_var, bootstyle="success-round-toggle").grid(row=0, column=4, padx=10, pady=7, sticky="w")
        settings.columnconfigure(5, weight=1)
        ttk.Label(settings, textvariable=self.roi_status_var).grid(row=1, column=0, columnspan=4, sticky="w", padx=10, pady=7)
        self._button(settings, text=self.tr("限定搜索范围"), command=self._select_photo_roi, bootstyle="info-outline").grid(row=1, column=4, padx=6, pady=7)
        self._button(settings, text=self.tr("清除范围"), command=self._clear_photo_roi, bootstyle="secondary-outline").grid(row=1, column=5, padx=6, pady=7, sticky="w")

        # Primary workflow actions.
        actions = ttk.Frame(outer)
        actions.pack(fill="x", pady=(0, 8))
        self.btn_all = self._button(actions, text=self.tr("一键分析并分类"), command=self.run_all, bootstyle="success", width=20)
        self.btn_all.pack(side="left", padx=(0, 8))
        self.btn_analyze = self._button(actions, text=self.tr("仅分析照片"), command=self.analyze_photos, bootstyle="primary-outline")
        self.btn_analyze.pack(side="left", padx=4)
        self.btn_run = self._button(actions, text=self.tr("执行分类"), command=self.organize_photos, bootstyle="primary-outline")
        self.btn_run.pack(side="left", padx=4)
        self._button(actions, text=self.tr("导出定位样例"), command=self._export_auto_locator_samples, bootstyle="info-outline").pack(side="left", padx=4)
        self._button(actions, text=self.tr("冲突详情"), command=self._show_conflicts, bootstyle="warning-outline").pack(side="left", padx=4)
        self._button(actions, text=self.tr("重新加载 CSV"), command=self._reload_mapping_csv, bootstyle="secondary-outline").pack(side="right", padx=4)
        self._button(actions, text=self.tr("打开 CSV"), command=self._open_mapping_csv, bootstyle="secondary-outline").pack(side="right", padx=4)

        self.progress = ttk.Progressbar(outer, mode="determinate")
        if BOOTSTRAP_AVAILABLE:
            try:
                self.progress.configure(bootstyle="success-striped")
            except Exception:
                pass
        self.progress.pack(fill="x", pady=(3, 5))
        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w", pady=(0, 8))

        # Results notebook.
        notebook = ttk.Notebook(outer)
        notebook.pack(fill="both", expand=True)
        map_tab = ttk.Frame(notebook, padding=6)
        photo_tab = ttk.Frame(notebook, padding=6)
        log_tab = ttk.Frame(notebook, padding=6)
        notebook.add(map_tab, text=self.tr("分类准则"))
        notebook.add(photo_tab, text=self.tr("识别结果"))
        notebook.add(log_tab, text=self.tr("运行日志"))

        map_tab.rowconfigure(0, weight=1); map_tab.columnconfigure(0, weight=1)
        self.map_tree = ttk.Treeview(map_tab, columns=("group", "count", "examples", "conflicts"), show="headings")
        for col, title, width in [("group", self.tr("目标文件夹"), 120), ("count", self.tr("编号数"), 90), ("examples", self.tr("编号示例"), 690), ("conflicts", self.tr("冲突"), 90)]:
            self.map_tree.heading(col, text=title); self.map_tree.column(col, width=width, anchor="w")
        mscroll = ttk.Scrollbar(map_tab, orient="vertical", command=self.map_tree.yview)
        self.map_tree.configure(yscrollcommand=mscroll.set); self.map_tree.grid(row=0, column=0, sticky="nsew"); mscroll.grid(row=0, column=1, sticky="ns")

        photo_tab.rowconfigure(0, weight=1); photo_tab.columnconfigure(0, weight=1)
        cols = ("filename", "code", "group", "confidence", "status", "matched_by")
        self.photo_tree = ttk.Treeview(photo_tab, columns=cols, show="headings")
        specs = [("filename", self.tr("图片"), 330), ("code", self.tr("识别编号"), 140), ("group", self.tr("目标文件夹"), 115), ("confidence", self.tr("置信度"), 90), ("status", self.tr("状态"), 140), ("matched_by", self.tr("匹配方式"), 180)]
        for col, title, width in specs:
            self.photo_tree.heading(col, text=title); self.photo_tree.column(col, width=width, anchor="w")
        pscroll = ttk.Scrollbar(photo_tab, orient="vertical", command=self.photo_tree.yview)
        self.photo_tree.configure(yscrollcommand=pscroll.set); self.photo_tree.grid(row=0, column=0, sticky="nsew"); pscroll.grid(row=0, column=1, sticky="ns")

        log_tab.rowconfigure(0, weight=1); log_tab.columnconfigure(0, weight=1)
        self.log_text = tk.Text(log_tab, wrap="word", height=18, relief="flat", borderwidth=0, font=("Consolas", 9), padx=10, pady=8, background="#111827", foreground="#E5E7EB", insertbackground="#E5E7EB", selectbackground="#374151")
        lscroll = ttk.Scrollbar(log_tab, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=lscroll.set); self.log_text.grid(row=0, column=0, sticky="nsew"); lscroll.grid(row=0, column=1, sticky="ns")

    def _metric_card(self, parent, col: int, caption: str, variable: tk.StringVar):
        """Render one metric card without LabelFrame constructor padding."""
        card = ttk.LabelFrame(parent, text="")
        card.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 5, 0 if col == 3 else 5))
        ttk.Label(card, textvariable=variable, style="Metric.TLabel").pack(anchor="w", padx=12, pady=(8, 0))
        ttk.Label(card, text=caption, style="MetricCaption.TLabel").pack(anchor="w", padx=12, pady=(0, 8))

    # ---------- ROI and automatic locator tools ----------
    def _clear_photo_roi(self):
        self.photo_roi = None
        self.roi_status_var.set(self._roi_status_text())

    def _select_photo_roi(self):
        inp_text = self.input_var.get().strip()
        sample = None
        if inp_text and Path(inp_text).is_dir():
            try:
                out = Path(self.output_var.get().strip()) if self.output_var.get().strip() else None
                candidates = scan_photo_files(Path(inp_text), out)
                if candidates:
                    sample = candidates[0]
            except Exception:
                sample = None
        if sample is None:
            p = filedialog.askopenfilename(
                title=self.tr("选择一张有编号的代表照片用于框选"),
                filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), (self.tr("所有文件"), "*.*")],
            )
            if not p:
                return
            sample = Path(p)
        try:
            image = open_image(sample)
        except Exception as exc:
            messagebox.showerror(self.tr("无法打开图片"), str(exc))
            return

        max_w, max_h = 1050, 680
        w, h = image.size
        scale = min(max_w / max(1, w), max_h / max(1, h), 1.0)
        dw, dh = max(1, int(w * scale)), max(1, int(h * scale))
        preview = image.resize((dw, dh), Image.Resampling.LANCZOS)
        win = tk.Toplevel(self)
        win.title(self.tr("限定编号搜索范围 · {name}", name=sample.name))
        win.transient(self)
        ttk.Label(win, text=self.tr("拖动鼠标框一个较大的搜索区域即可。程序仍会在区域内部自动寻找小号或倾斜编号。"), padding=10).pack(anchor="w")
        canvas = tk.Canvas(win, width=dw, height=dh, cursor="crosshair", highlightthickness=0)
        canvas.pack(padx=10, pady=4)
        tk_img = ImageTk.PhotoImage(preview)
        canvas.create_image(0, 0, anchor="nw", image=tk_img)
        canvas.image = tk_img
        state = {"start": None, "rect": None, "coords": None}

        if self.photo_roi:
            x1, y1, x2, y2 = self.photo_roi
            coords = (x1 * dw, y1 * dh, x2 * dw, y2 * dh)
            state["coords"] = coords
            state["rect"] = canvas.create_rectangle(*coords, outline="#EF4444", width=3)

        def on_press(event):
            x = max(0, min(dw, event.x)); y = max(0, min(dh, event.y))
            state["start"] = (x, y)
            if state["rect"] is not None:
                canvas.delete(state["rect"])
            state["rect"] = canvas.create_rectangle(x, y, x, y, outline="#EF4444", width=3)

        def on_drag(event):
            if state["start"] is None:
                return
            x0, y0 = state["start"]
            x = max(0, min(dw, event.x)); y = max(0, min(dh, event.y))
            canvas.coords(state["rect"], x0, y0, x, y)

        def on_release(event):
            if state["start"] is None:
                return
            x0, y0 = state["start"]
            x = max(0, min(dw, event.x)); y = max(0, min(dh, event.y))
            x1, x2 = sorted((x0, x)); y1, y2 = sorted((y0, y))
            state["coords"] = (x1, y1, x2, y2) if x2-x1 >= 10 and y2-y1 >= 10 else None

        canvas.bind("<ButtonPress-1>", on_press)
        canvas.bind("<B1-Motion>", on_drag)
        canvas.bind("<ButtonRelease-1>", on_release)
        bar = ttk.Frame(win, padding=10)
        bar.pack(fill="x")

        def confirm():
            coords = state.get("coords")
            if not coords:
                messagebox.showwarning(self.tr("未框选"), self.tr("请先用鼠标框出搜索区域。"), parent=win)
                return
            x1, y1, x2, y2 = coords
            roi = (x1 / dw, y1 / dh, x2 / dw, y2 / dh)
            self.photo_roi = roi
            self.roi_status_var.set(self._roi_status_text())
            win.destroy()

        self._button(bar, text=self.tr("确定"), command=confirm, bootstyle="primary").pack(side="right", padx=4)
        self._button(bar, text=self.tr("取消"), command=win.destroy, bootstyle="secondary-outline").pack(side="right", padx=4)
        win.grab_set()

    def _export_auto_locator_samples(self):
        if self._is_busy():
            return
        inp_text = self.input_var.get().strip()
        out_text = self.output_var.get().strip()
        if not inp_text or not Path(inp_text).is_dir() or not out_text:
            messagebox.showerror(self.tr("路径错误"), self.tr("请先选择待分类照片目录和输出目录。"))
            return

        def work():
            try:
                files = scan_photo_files(Path(inp_text), Path(out_text))[:12]
                if not files:
                    raise RuntimeError("待分类目录中没有图片。")
                dest = Path(out_text) / "报告" / "自动定位样例"
                if dest.exists():
                    shutil.rmtree(dest)
                dest.mkdir(parents=True, exist_ok=True)
                red_hits = 0
                card_hits = 0
                for i, path in enumerate(files, 1):
                    self.set_progress(i - 1, len(files), f"自动定位样例 {i}/{len(files)}")
                    image = open_image(path)
                    work_img = crop_normalized_roi(image, self.photo_roi)
                    overlay = work_img.copy()
                    draw = ImageDraw.Draw(overlay)
                    mapped = list(find_rotated_red_code_candidates(work_img, max_candidates=4, max_side=1900))
                    mode = "GLOBAL"
                    if not mapped and bool(self.auto_locate_var.get()):
                        mode = "TILE"
                        for tile, (ox, oy) in iter_overlapping_search_tiles(work_img):
                            for line, meta in find_rotated_red_code_candidates(tile, max_candidates=2, max_side=1750):
                                poly = [[x+ox, y+oy] for x, y in meta.get("polygon", [])]
                                m2 = dict(meta); m2["polygon"] = poly
                                if poly:
                                    xs=[q[0] for q in poly]; ys=[q[1] for q in poly]
                                    m2["bbox"]=[int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
                                mapped.append((line, m2))
                            if len(mapped) >= 4:
                                break
                    if mapped:
                        red_hits += 1
                    for j, (line, meta) in enumerate(mapped[:4], 1):
                        poly = meta.get("polygon") or []
                        if len(poly) == 4:
                            draw.line([tuple(poly[k]) for k in range(4)] + [tuple(poly[0])], fill="lime" if j == 1 else "cyan", width=max(2, overlay.width // 400))
                        line.save(dest / f"{i:02d}_{path.stem}_{mode}_CAND{j}.png")
                    if not mapped:
                        cards = find_white_card_candidates(work_img, max_cards=3) if bool(self.auto_locate_var.get()) else []
                        if cards:
                            card_hits += 1
                        for j, (crop, box, score) in enumerate(cards[:3], 1):
                            x1, y1, x2, y2 = box
                            draw.rectangle((x1, y1, x2, y2), outline="orange", width=max(2, overlay.width // 400))
                            crop.save(dest / f"{i:02d}_{path.stem}_CARD{j}.png")
                    overlay.save(dest / f"{i:02d}_{path.stem}_BOX.jpg", quality=94)
                self.set_progress(len(files), len(files), "自动定位样例导出完成")
                self.log(f"自动定位样例：红字候选 {red_hits}/{len(files)}；仅白牌兜底 {card_hits}。")
                self.event_queue.put(("done", f"自动定位样例已导出：\n{dest}"))
            except Exception as exc:
                self.log(traceback.format_exc())
                self.event_queue.put(("error", str(exc)))
        self._start_worker(work)

    # ---------- CSV and path management ----------
    def _create_csv_template(self):
        p = filedialog.asksaveasfilename(
            title=self.tr("保存分类 CSV 模板"), defaultextension=".csv",
            initialfile="编号映射_模板.csv", filetypes=[("CSV", "*.csv")]
        )
        if not p:
            return
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["group", "code"])
            w.writerow(["004", "D016"])
            w.writerow(["004", "1836"])
            w.writerow(["009", "D1000"])
        messagebox.showinfo(self.tr("模板已生成"), (f"Created:\n{p}\n\nKeep two columns: group,code." if self.language_code == "en" else f"已生成：\n{p}\n\n保留两列 group,code；每一行代表一个编号所属的目标文件夹。"))

    def _load_manual_csv(self, path: Path, show_dialog: bool = True):
        mapping = RequirementMapping.load_csv(path)
        if not mapping.group_to_codes:
            raise ValueError("CSV 中没有读到有效映射。至少需要两列：group,code。")
        self.mapping = mapping
        self.manual_csv_var.set(str(path))
        self.mapping_source_var.set(("Loaded: " if self.language_code == "en" else "已加载：") + path.name)
        self._refresh_mapping_tree()
        conflicts = {c: sorted(gs) for c, gs in mapping.code_to_groups.items() if len(gs) > 1}
        self.log(f"已导入人工核查 CSV：{path}")
        self.log(f"分类准则：{len(mapping.group_to_codes)} 个目标文件夹，{len(mapping.code_to_groups)} 个唯一编号。")
        if conflicts:
            sample = ", ".join(f"{c}→{'/'.join(gs)}" for c, gs in list(sorted(conflicts.items()))[:10])
            self.log(f"⚠ 发现 {len(conflicts)} 个跨文件夹重复编号：{sample}")
            if show_dialog:
                messagebox.showwarning(
                    "发现冲突编号",
                    f"CSV 已加载，但有 {len(conflicts)} 个编号同时属于多个目标文件夹。\n"
                    "这些编号不会被强行分类，而会进入“待人工确认/编号冲突”。\n\n" + sample,
                )
        self._persist_mapping_snapshot()
        self.status_var.set(self.tr("分类准则已加载。可以直接分析照片，或使用“一键分析并分类”。"))
        return mapping

    def _choose_manual_csv(self):
        p = filedialog.askopenfilename(title=self.tr("选择人工核查的编号映射 CSV"), filetypes=[("CSV", "*.csv"), (self.tr("所有文件"), "*.*")])
        if not p:
            return
        try:
            self._load_manual_csv(Path(p), show_dialog=True)
        except Exception as exc:
            messagebox.showerror(self.tr("CSV 加载失败"), str(exc))

    def _choose_input(self):
        p = filedialog.askdirectory(title=self.tr("选择待分类照片目录"))
        if p:
            self.input_var.set(p)
            if not self.output_var.get():
                self.output_var.set(str(Path(p).parent / (Path(p).name + "_分类结果")))

    def _choose_output(self):
        p = filedialog.askdirectory(title=self.tr("选择输出目录"))
        if p:
            self.output_var.set(p)
            self._persist_mapping_snapshot()

    def _open_output(self):
        text = self.output_var.get().strip()
        if not text:
            messagebox.showinfo(self.tr("提示"), self.tr("请先选择输出目录。"))
            return
        p = Path(text)
        p.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(p))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                os.system(f'open "{p}"')
            else:
                os.system(f'xdg-open "{p}"')
        except Exception as exc:
            messagebox.showerror(self.tr("无法打开"), str(exc))

    def _mapping_csv_path(self) -> Path:
        out = self.output_var.get().strip()
        return Path(out) / "报告" / "编号映射.csv" if out else Path("编号映射.csv")

    def _persist_mapping_snapshot(self):
        if not self.mapping.group_to_codes:
            return
        out = self.output_var.get().strip()
        if not out:
            return
        report = Path(out) / "报告"
        report.mkdir(parents=True, exist_ok=True)
        self.mapping.save_csv(report / "编号映射.csv")
        self.mapping.save_json(report / "编号映射.json")

    def _open_mapping_csv(self):
        candidates = []
        manual = self.manual_csv_var.get().strip()
        if manual:
            candidates.append(Path(manual))
        candidates.append(self._mapping_csv_path())
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            messagebox.showinfo(self.tr("提示"), self.tr("请先导入人工核查 CSV。"))
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                messagebox.showinfo(self.tr("文件位置"), str(path))
        except Exception as exc:
            messagebox.showerror(self.tr("无法打开"), str(exc))

    def _reload_mapping_csv(self):
        if self._is_busy():
            return
        manual = self.manual_csv_var.get().strip()
        path = Path(manual) if manual else self._mapping_csv_path()
        if not path.exists():
            messagebox.showerror(self.tr("找不到 CSV"), str(path))
            return
        try:
            self._load_manual_csv(path, show_dialog=False)
            self.log(f"已重新加载分类准则：{path}")
        except Exception as exc:
            messagebox.showerror(self.tr("加载失败"), str(exc))

    def _show_conflicts(self):
        self.mapping.rebuild_indexes()
        conflicts = {c: sorted(gs) for c, gs in self.mapping.code_to_groups.items() if len(gs) > 1}
        if not conflicts:
            messagebox.showinfo(self.tr("冲突检查"), self.tr("当前 CSV 未发现跨文件夹重复编号。"))
            return
        lines = [f"{code}  →  {' / '.join(groups)}" for code, groups in sorted(conflicts.items())]
        win = tk.Toplevel(self)
        win.title(self.tr("冲突编号 · {count} 项", count=len(lines)))
        win.geometry("560x420")
        text = tk.Text(win, wrap="none", font=("Consolas", 10), padx=10, pady=10)
        text.pack(fill="both", expand=True, padx=10, pady=10)
        text.insert("1.0", "\n".join(lines))
        text.configure(state="disabled")

    # ---------- event / state ----------
    def log(self, text: str):
        self.event_queue.put(("log", str(text)))

    def set_progress(self, current: int, total: int, text: str = ""):
        self.event_queue.put(("progress", current, total, text))

    def _drain_events(self):
        try:
            while True:
                event = self.event_queue.get_nowait()
                kind = event[0]
                if kind == "log":
                    self.log_text.insert("end", event[1] + "\n")
                    self.log_text.see("end")
                elif kind == "progress":
                    cur, total, text = event[1], event[2], event[3]
                    self.progress["maximum"] = max(total, 1)
                    self.progress["value"] = cur
                    if text:
                        self.status_var.set(text)
                elif kind == "mapping_ready":
                    self._refresh_mapping_tree()
                elif kind == "results_ready":
                    self._refresh_photo_tree()
                elif kind == "done":
                    self.worker = None
                    self._set_buttons_state("normal")
                    self.status_var.set(event[1])
                elif kind == "error":
                    self.worker = None
                    self._set_buttons_state("normal")
                    self.status_var.set("发生错误")
                    messagebox.showerror(self.tr("错误"), event[1])
        except queue.Empty:
            pass
        self.after(100, self._drain_events)

    def _set_buttons_state(self, state: str):
        for btn in (self.btn_analyze, self.btn_run, self.btn_all):
            btn.configure(state=state)

    def _is_busy(self) -> bool:
        if self.worker and self.worker.is_alive():
            messagebox.showinfo(self.tr("正在运行"), self.tr("当前任务尚未完成。"))
            return True
        return False

    def _ensure_mapping_ready(self):
        if self.mapping.group_to_codes:
            return
        p = self.manual_csv_var.get().strip()
        if not p:
            raise ValueError("请先导入人工核查过的分类 CSV。")
        path = Path(p)
        if not path.exists():
            raise ValueError("所选分类 CSV 不存在。")
        self._load_manual_csv(path, show_dialog=False)

    def _snapshot_config(self, need_mapping=True) -> tuple[Path, Path, float, str]:
        inp_text = self.input_var.get().strip()
        out_text = self.output_var.get().strip()
        if need_mapping:
            self._ensure_mapping_ready()
        if not inp_text:
            raise ValueError("请选择待分类照片目录。")
        if not out_text:
            raise ValueError("请选择输出目录。")
        inp = Path(inp_text)
        out = Path(out_text)
        if not inp.exists() or not inp.is_dir():
            raise ValueError("请选择有效的待分类照片目录。")
        try:
            if inp.resolve() == out.resolve():
                raise ValueError("输出目录不能与待分类目录相同。")
        except FileNotFoundError:
            pass
        out.mkdir(parents=True, exist_ok=True)
        self._persist_mapping_snapshot()
        return inp, out, float(self.conf_var.get()), self.mode_var.get()

    def _start_worker(self, target):
        if self._is_busy():
            return
        self._set_buttons_state("disabled")
        self.progress["value"] = 0
        self.worker = threading.Thread(target=target, daemon=True)
        self.worker.start()

    def _refresh_mapping_tree(self):
        for item in self.map_tree.get_children():
            self.map_tree.delete(item)
        self.mapping.rebuild_indexes()
        conflicts = {c: gs for c, gs in self.mapping.code_to_groups.items() if len(gs) > 1}
        for group in sorted(self.mapping.group_to_codes):
            codes = sorted(self.mapping.group_to_codes[group])
            group_conflicts = [c for c in codes if c in conflicts]
            examples = ", ".join(codes[:18]) + (" …" if len(codes) > 18 else "")
            self.map_tree.insert("", "end", values=(group, len(codes), examples, len(group_conflicts)))
        self.group_count_var.set(str(len(self.mapping.group_to_codes)))
        self.code_count_var.set(str(len(self.mapping.code_to_groups)))
        self.conflict_count_var.set(str(len(conflicts)))

    def _refresh_photo_tree(self):
        for item in self.photo_tree.get_children():
            self.photo_tree.delete(item)
        for r in self.results:
            self.photo_tree.insert("", "end", values=(r.filename, r.recognized_code, r.group, f"{r.confidence:.2f}", self._display_status(r.status), r.matched_by))
        self.matched_count_var.set(str(sum(r.status == "已匹配" for r in self.results)))

    # ---------- Photo analysis and file classification ----------
    def analyze_photos(self):
        if self._is_busy():
            return
        try:
            inp, out, conf, _mode = self._snapshot_config(True)
        except Exception as exc:
            messagebox.showerror(self.tr("无法开始"), str(exc))
            return

        def work():
            try:
                files = scan_photo_files(inp, out)
                if not files:
                    raise RuntimeError("待分类目录中没有找到支持的图片。")
                analyzer = PhotoAnalyzer(self.ocr, self.rapid, self.log, photo_roi=self.photo_roi, auto_locate=bool(self.auto_locate_var.get()))
                results: list[PhotoResult] = []
                self.log(f"开始分析 {len(files)} 张图片。分类准则来自人工核查 CSV。")
                if bool(self.auto_locate_var.get()):
                    self.log("自动定位：全图任意角度红字 → 重叠分块小目标搜索 → 白牌兜底。")
                if self.photo_roi is not None:
                    self.log(f"人工搜索范围：{self.photo_roi}")
                    report_dir = out / "报告"
                    report_dir.mkdir(parents=True, exist_ok=True)
                    (report_dir / "照片识别区域.json").write_text(json.dumps({"roi_normalized": list(self.photo_roi)}, ensure_ascii=False, indent=2), encoding="utf-8")
                for i, path in enumerate(files, start=1):
                    self.set_progress(i - 1, len(files), f"识别 {i}/{len(files)} · {path.name}")
                    r = analyzer.analyze_one(path, self.mapping, conf)
                    results.append(r)
                    self.log(f"  {path.name} → {r.recognized_code or '(无)'} → {r.group or '(未分组)'} [{r.status}]")
                    if r.error:
                        self.log(f"      ↳ {r.error}")
                self.results = results
                write_results_csv(out / "报告" / "照片识别结果.csv", results)
                self.set_progress(len(files), len(files), "照片分析完成")
                self.event_queue.put(("results_ready",))
                matched = sum(r.status == "已匹配" for r in results)
                self.event_queue.put(("done", f"分析完成：{matched}/{len(results)} 张可直接分类。"))
            except Exception as exc:
                self.log(traceback.format_exc())
                self.event_queue.put(("error", str(exc)))
        self._start_worker(work)

    def organize_photos(self):
        if self._is_busy():
            return
        if not self.results:
            messagebox.showinfo(self.tr("提示"), self.tr("请先分析照片。"))
            return
        try:
            _inp, out, _conf, mode = self._snapshot_config(True)
        except Exception as exc:
            messagebox.showerror(self.tr("无法开始"), str(exc))
            return
        action = ("move" if mode == "move" else "copy") if self.language_code == "en" else ("移动" if mode == "move" else "复制")
        prompt = (
            f"The program will {action} images into code folders according to the analysis.\n\n"
            "Unrecognized or conflicting images will go to the review folder. Continue?"
            if self.language_code == "en"
            else f"将按分析结果{action}图片到编号文件夹。\n\n未识别或有冲突的图片会进入“待人工确认”。\n是否继续？"
        )
        if not messagebox.askyesno(self.tr("确认执行"), prompt):
            return

        def work():
            try:
                total = len(self.results)
                for i, r in enumerate(self.results, start=1):
                    self.set_progress(i - 1, total, f"整理 {i}/{total} · {r.filename}")
                    src = Path(r.source)
                    if not src.exists():
                        r.status = "源文件不存在"; r.error = "整理时源文件不存在"; continue
                    dest = destination_for_result(out, r)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if mode == "move":
                        shutil.move(str(src), str(dest))
                    else:
                        shutil.copy2(str(src), str(dest))
                    r.destination = str(dest)
                write_results_csv(out / "报告" / "照片识别结果.csv", self.results)
                self.set_progress(total, total, "整理完成")
                self.event_queue.put(("results_ready",))
                self.log(f"整理完成：{out}")
                self.event_queue.put(("done", "分类整理完成。"))
            except Exception as exc:
                self.log(traceback.format_exc())
                self.event_queue.put(("error", str(exc)))
        self._start_worker(work)

    def run_all(self):
        if self._is_busy():
            return
        try:
            inp, out, conf, mode = self._snapshot_config(True)
        except Exception as exc:
            messagebox.showerror(self.tr("无法开始"), str(exc))
            return
        if mode == "move" and not messagebox.askyesno(self.tr("移动原图确认"), "Move mode is enabled. Analyze & Sort will move source files. Continue?" if self.language_code == "en" else "当前模式为“移动原图”。一键处理会移动源文件，是否继续？"):
            return

        def work():
            try:
                report_dir = out / "报告"
                report_dir.mkdir(parents=True, exist_ok=True)
                self.mapping.save_csv(report_dir / "编号映射.csv")
                self.mapping.save_json(report_dir / "编号映射.json")
                files = scan_photo_files(inp, out)
                if not files:
                    raise RuntimeError("待分类目录中没有找到支持的图片。")
                analyzer = PhotoAnalyzer(self.ocr, self.rapid, self.log, photo_roi=self.photo_roi, auto_locate=bool(self.auto_locate_var.get()))
                results: list[PhotoResult] = []
                self.log(f"一键处理开始：{len(files)} 张图片。")
                for i, path in enumerate(files, start=1):
                    self.set_progress(i - 1, len(files), f"识别 {i}/{len(files)} · {path.name}")
                    results.append(analyzer.analyze_one(path, self.mapping, conf))
                self.results = results
                write_results_csv(report_dir / "照片识别结果.csv", results)
                self.event_queue.put(("results_ready",))
                matched = sum(r.status == "已匹配" for r in results)
                self.log(f"识别完成：{matched}/{len(results)} 张可直接匹配。")

                for i, r in enumerate(results, start=1):
                    self.set_progress(i - 1, len(results), f"整理 {i}/{len(results)} · {r.filename}")
                    src = Path(r.source)
                    if not src.exists():
                        r.status = "源文件不存在"; r.error = "整理时源文件不存在"; continue
                    dest = destination_for_result(out, r)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if mode == "move":
                        shutil.move(str(src), str(dest))
                    else:
                        shutil.copy2(str(src), str(dest))
                    r.destination = str(dest)
                write_results_csv(report_dir / "照片识别结果.csv", results)
                self.set_progress(len(results), len(results), "全部完成")
                self.event_queue.put(("results_ready",))
                self.event_queue.put(("done", f"全部完成：{matched}/{len(results)} 张进入编号文件夹，其余进入待人工确认。"))
            except Exception as exc:
                self.log(traceback.format_exc())
                self.event_queue.put(("error", str(exc)))
        self._start_worker(work)


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
