"""纯 Linux CPU RapidOCR 池封装（支持按像素 ROI 裁剪与坐标回映射）。"""

from __future__ import annotations

import contextlib
import os
import queue
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np


_ORT_INIT_LOCK = threading.Lock()


def _apply_cpu_thread_env_guards() -> None:
    """收口 BLAS / OpenMP / OpenCV 内部多线程，避免与 ONNXRuntime 叠加制造线程踩踏。"""
    for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(env_key, "1")
    try:
        import cv2  # noqa: PLC0415

        if hasattr(cv2, "setNumThreads"):
            cv2.setNumThreads(1)
    except Exception:
        pass


def _configure_ort_session_options(sess_opt: Any, *, intra_threads: int) -> Any:
    """强制为 ONNX SessionOptions 封顶线程数、设顺序执行并关闭 spin-waiting。"""
    n_intra = max(1, int(intra_threads))
    sess_opt.intra_op_num_threads = n_intra
    sess_opt.inter_op_num_threads = 1
    try:
        import onnxruntime as ort  # noqa: PLC0415

        exec_mode = getattr(ort, "ExecutionMode", None)
        if exec_mode is not None and hasattr(exec_mode, "ORT_SEQUENTIAL"):
            sess_opt.execution_mode = exec_mode.ORT_SEQUENTIAL
    except Exception:
        pass
    add_cfg = getattr(sess_opt, "add_session_config_entry", None)
    if callable(add_cfg):
        for cfg_key in ("session.intra_op.allow_spinning", "session.inter_op.allow_spinning"):
            try:
                add_cfg(cfg_key, "0")
            except Exception:
                pass
    return sess_opt


@contextlib.contextmanager
def _patched_ort_session_options(intra_threads: int) -> Iterator[None]:
    """在 RapidOCR 构建 ONNX Session 期间串行拦截 SessionOptions，兼容静默忽略 kwargs 的版本。"""
    with _ORT_INIT_LOCK:
        orig_targets: List[Tuple[Any, Any]] = []
        try:
            import onnxruntime as ort  # noqa: PLC0415
        except Exception:
            ort = None
        try:
            import rapidocr_onnxruntime.utils as rapid_utils  # noqa: PLC0415
        except Exception:
            rapid_utils = None

        base_cls = getattr(rapid_utils, "SessionOptions", None) or getattr(ort, "SessionOptions", None)
        if base_cls is None:
            yield
            return

        def _guarded_session_options(*args: Any, **kwargs: Any) -> Any:
            opt = base_cls(*args, **kwargs)
            return _configure_ort_session_options(opt, intra_threads=intra_threads)

        for mod in (rapid_utils, ort):
            if mod is not None and hasattr(mod, "SessionOptions"):
                orig_targets.append((mod, getattr(mod, "SessionOptions")))
                setattr(mod, "SessionOptions", _guarded_session_options)
        try:
            yield
        finally:
            for mod, orig_cls in orig_targets:
                setattr(mod, "SessionOptions", orig_cls)


@dataclass(frozen=True)
class OcrWord:
    text: str
    score: float
    bbox: Tuple[int, int, int, int]

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) // 2, (y1 + y2) // 2

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "score": round(self.score, 3), "bbox": list(self.bbox)}


def _default_engine_factory(intra_threads: int = 2, *, use_angle_cls: bool = False) -> Any:
    _apply_cpu_thread_env_guards()
    from rapidocr_onnxruntime import RapidOCR

    n_intra = max(1, int(intra_threads))
    with _patched_ort_session_options(n_intra):
        try:
            return RapidOCR(
                intra_op_num_threads=n_intra,
                inter_op_num_threads=1,
                use_angle_cls=bool(use_angle_cls),
            )
        except TypeError:
            try:
                return RapidOCR(use_angle_cls=bool(use_angle_cls))
            except TypeError:
                return RapidOCR()


class RapidOcrPool:
    """固定大小 RapidOCR CPU 实例池（onnxruntime 释放 GIL，可安全并发服务多实例）。"""

    def __init__(
        self,
        workers: int = 2,
        *,
        intra_threads: int = 2,
        use_angle_cls: bool = False,
        engine_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        _apply_cpu_thread_env_guards()
        self._workers = max(1, int(workers))
        self._intra_threads = max(1, int(intra_threads))
        self._use_angle_cls = bool(use_angle_cls)
        self._factory = engine_factory or (
            lambda: _default_engine_factory(self._intra_threads, use_angle_cls=self._use_angle_cls)
        )
        self._pool: queue.Queue[Any] = queue.Queue(maxsize=self._workers)
        self._created = 0
        self._init_lock = threading.Lock()

    @property
    def workers(self) -> int:
        return self._workers

    @property
    def intra_threads(self) -> int:
        return self._intra_threads

    @property
    def use_angle_cls(self) -> bool:
        return self._use_angle_cls

    @property
    def created(self) -> int:
        return self._created

    def diagnostics(self) -> Dict[str, Any]:
        """返回只读 OCR 池诊断快照（供 /v1/health、/v1/metrics 与单测校验）。"""
        return {
            "workers": self._workers,
            "intra_threads": self._intra_threads,
            "inter_threads": 1,
            "allow_spinning": False,
            "use_angle_cls": self._use_angle_cls,
            "created": self._created,
            "idle": self._pool.qsize(),
        }

    def _acquire(self) -> Any:
        try:
            return self._pool.get_nowait()
        except queue.Empty:
            pass
        with self._init_lock:
            if self._created < self._workers:
                engine = self._factory()
                self._created += 1
                return engine
        return self._pool.get()

    def _release(self, engine: Any) -> None:
        self._pool.put(engine)

    def recognize(
        self,
        bgr: np.ndarray,
        *,
        roi: Optional[Sequence[int]] = None,
        min_score: float = 0.45,
    ) -> List[OcrWord]:
        """对整帧或指定像素 ROI 执行 OCR，返回的 bbox 始终在整帧坐标系下。"""
        h, w = bgr.shape[:2]
        ox, oy = 0, 0
        crop = bgr
        if roi is not None:
            x1 = max(0, min(w, int(roi[0])))
            y1 = max(0, min(h, int(roi[1])))
            x2 = max(x1, min(w, int(roi[2])))
            y2 = max(y1, min(h, int(roi[3])))
            if x2 - x1 < 4 or y2 - y1 < 4:
                return []
            ox, oy = x1, y1
            crop = bgr[y1:y2, x1:x2]

        engine = self._acquire()
        try:
            raw_res = engine(crop)
            items = raw_res[0] if isinstance(raw_res, tuple) else raw_res
            words: List[OcrWord] = []
            for entry in items or ():
                if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                    continue
                poly, txt, score = entry[0], str(entry[1] or "").strip(), float(entry[2])
                if not txt or score < min_score:
                    continue
                xs = [float(p[0]) for p in poly]
                ys = [float(p[1]) for p in poly]
                words.append(
                    OcrWord(
                        text=txt,
                        score=score,
                        bbox=(
                            int(round(min(xs))) + ox,
                            int(round(min(ys))) + oy,
                            int(round(max(xs))) + ox,
                            int(round(max(ys))) + oy,
                        ),
                    )
                )
            # 小 ROI 单行数字兜底与紧裁防截断：
            # 1) RapidOCR 检测器常漏检独立单位数（如摆摊底栏金币 "0"），紧缩前景墨迹并 2x 放大直调 text_recognizer；
            # 2) 对 <=48px 高紧裁数字框（如 cultivation_panel.silver_digits_area 176x34），DBNet 贴边易把 "1,061,963" 截断误读成 "60"，
            #    当原始检测为空或仅得到极短片段（<=3 字符）时，追加 12px 边缘复制填充复检与 compact 2x 识别择优。
            if (
                roi is not None
                and crop.shape[0] <= 80
                and crop.shape[1] <= 360
                and hasattr(engine, "text_recognizer")
            ):
                max_tok_len = max((len(w.text) for w in words), default=0)
                if not words:
                    words = self._recognize_compact_roi_line(
                        engine, crop, ox, oy, min_score=min(float(min_score), 0.35)
                    )
                elif crop.shape[0] <= 48 and crop.shape[1] <= 260 and max_tok_len <= 3:
                    candidates: List[List[OcrWord]] = [words]
                    padded_words = self._recognize_padded_roi(
                        engine, crop, ox, oy, pad=12, min_score=min_score
                    )
                    if padded_words:
                        candidates.append(padded_words)
                    compact_words = self._recognize_compact_roi_line(
                        engine, crop, ox, oy, min_score=min(float(min_score), 0.35)
                    )
                    if compact_words:
                        candidates.append(compact_words)
                    words = max(
                        candidates,
                        key=lambda ws: (
                            sum(len(re.sub(r"\s+", "", it.text)) for it in ws),
                            max((it.score for it in ws), default=0.0),
                        ),
                    )
            return words
        finally:
            self._release(engine)

    @staticmethod
    def _recognize_padded_roi(
        engine: Any,
        crop: np.ndarray,
        ox: int,
        oy: int,
        *,
        pad: int = 12,
        min_score: float = 0.45,
    ) -> List[OcrWord]:
        try:
            import cv2

            p = max(4, int(pad))
            padded = cv2.copyMakeBorder(crop, p, p, p, p, cv2.BORDER_REPLICATE)
            raw_res = engine(padded)
            items = raw_res[0] if isinstance(raw_res, tuple) else raw_res
            ch, cw = crop.shape[:2]
            out: List[OcrWord] = []
            for entry in items or ():
                if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                    continue
                poly, txt, score = entry[0], str(entry[1] or "").strip(), float(entry[2])
                if not txt or score < min_score:
                    continue
                xs = [float(pt[0]) - p for pt in poly]
                ys = [float(pt[1]) - p for pt in poly]
                bx1 = max(0, min(cw, int(round(min(xs))))) + ox
                by1 = max(0, min(ch, int(round(min(ys))))) + oy
                bx2 = max(0, min(cw, int(round(max(xs))))) + ox
                by2 = max(0, min(ch, int(round(max(ys))))) + oy
                out.append(OcrWord(text=txt, score=score, bbox=(bx1, by1, max(bx1 + 1, bx2), max(by1 + 1, by2))))
            return out
        except Exception:
            return []

    @staticmethod
    def _recognize_compact_roi_line(
        engine: Any,
        crop: np.ndarray,
        ox: int,
        oy: int,
        *,
        min_score: float = 0.35,
    ) -> List[OcrWord]:
        try:
            import cv2

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            bg = float(np.median(gray))
            diff = np.abs(gray.astype(np.int16) - int(round(bg)))
            ys, xs = np.where(diff > 35)
            if ys.size < 6:
                return []
            ch, cw = crop.shape[:2]
            tx1 = max(0, int(xs.min()) - 5)
            ty1 = max(0, int(ys.min()) - 2)
            tx2 = min(cw, int(xs.max()) + 6)
            ty2 = min(ch, int(ys.max()) + 3)
            tight = crop[ty1:ty2, tx1:tx2]
            if tight.size == 0:
                return []
            up2 = cv2.resize(tight, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            rec_out = engine.text_recognizer([up2])
            rec_list = rec_out[0] if isinstance(rec_out, tuple) else rec_out
            if not rec_list:
                return []
            first = rec_list[0]
            if not isinstance(first, (list, tuple)) or len(first) < 2:
                return []
            txt = str(first[0] or "").strip()
            score = float(first[1])
            if not txt or score < min_score:
                return []
            return [OcrWord(text=txt, score=score, bbox=(ox + tx1, oy + ty1, ox + tx2, oy + ty2))]
        except Exception:
            return []
