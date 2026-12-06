"""单帧「截图增强」：对当前画面按预设标准做一次增强。

用途：全屏查看时点「截图并增强」，把这一帧抓下来，按用户选的**预设标准**
离线处理一遍，结果进入右侧列表。与实时链路共用同一套增强器，因此
「看到什么」和「截下来增强成什么」口径一致。

预设是可选的「标准」，例如轻量 / 标准 / 超分 2×/4× / 取证放大。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .modes import build_for_mode
from .planner import EnhancePlan
from .quality import QualityAnalyzer


@dataclass(frozen=True)
class StillPreset:
    key: str
    label: str
    mode: str        # 用哪个增强档位（realtime/balanced/forensic）选增强器
    lowlight: bool
    denoise: bool
    deblur: bool
    sr: bool
    scale: int


STILL_PRESETS: tuple[StillPreset, ...] = (
    StillPreset("light", "轻量：低光 + 降噪", "realtime", True, True, False, False, 1),
    StillPreset("standard", "标准：低光 + 降噪 + 去模糊", "balanced", True, True, True, False, 1),
    StillPreset("sr2", "超分 2×", "balanced", False, False, False, True, 2),
    StillPreset("sr4", "超分 4×", "balanced", False, False, False, True, 4),
    # 取证档走 AI 超分：前置传统降噪/去模糊会与超分模型形成「双重涂抹」，
    # 画面呈油画感；同时全图 4× 会把 1080p 撑到 8K，既慢又难以预览。
    # 因此这里只保留低光 + AI 超分，默认 2×，由 limit_long_edge 兜底尺寸。
    StillPreset("forensic", "取证放大：低光 + 超分 2×", "balanced", True, False, False, True, 2),
)
PRESET_MAP = {p.key: p for p in STILL_PRESETS}

# 全图输出的硬上限（长边像素）。防止「小图 4× 没问题、大图 4× 直接 8K」把页面和内存撑爆。
MAX_STILL_LONG_EDGE = 2560


def list_presets() -> list[dict]:
    return [{"key": p.key, "label": p.label} for p in STILL_PRESETS]


def limit_long_edge(frame: np.ndarray, max_edge: int = MAX_STILL_LONG_EDGE) -> np.ndarray:
    """等比缩小到长边不超过 ``max_edge``（只缩不放，``max_edge<=0`` 表示不限制）。

    抽成独立纯函数有两个好处：一是便于单测直接钉住「长边 2560」这条硬约束；
    二是超分对齐尺寸与最终保护共用同一个出口，不会漏掉某条分支。
    """
    if max_edge <= 0:
        return frame
    height, width = frame.shape[:2]
    long_edge = max(height, width)
    if long_edge <= max_edge:
        return frame
    ratio = max_edge / float(long_edge)
    target = (max(1, int(round(width * ratio))), max(1, int(round(height * ratio))))
    return cv2.resize(frame, target, interpolation=cv2.INTER_AREA)


def enhance_still(
    frame: np.ndarray,
    preset_key: str,
    *,
    models_dir: str | Path | None = None,
    max_long_edge: int = MAX_STILL_LONG_EDGE,
) -> tuple[np.ndarray, StillPreset]:
    """对单帧按预设增强，返回 (增强后帧, 预设)。

    若超分模型原生倍率（如 ONNX 的 4×）与预设要求不一致，按预设目标尺寸缩放对齐，
    保证「超分 2×」就真的输出 2×。最后一律过 ``limit_long_edge`` 做输出尺寸保护；
    调用方确实需要超大图时可显式传 ``max_long_edge=0`` 关闭。
    """
    preset = PRESET_MAP.get(preset_key) or PRESET_MAP["standard"]
    enhancer, _policy, _info = build_for_mode(preset.mode, models_dir=models_dir)
    quality = QualityAnalyzer().analyze(frame)

    plan = EnhancePlan(
        run_lowlight=preset.lowlight,
        run_denoise=preset.denoise,
        run_deblur=preset.deblur,
        run_sr=preset.sr,
        scale=preset.scale,
        noise_sigma=quality.noise_sigma,
        reason=f"截图增强：{preset.label}",
    )
    output = enhancer.enhance(frame, plan)

    if preset.sr and preset.scale:
        height, width = frame.shape[:2]
        target = (width * preset.scale, height * preset.scale)
        if (output.shape[1], output.shape[0]) != target:
            interp = cv2.INTER_AREA if output.shape[1] > target[0] else cv2.INTER_LANCZOS4
            output = cv2.resize(output, target, interpolation=interp)
    return limit_long_edge(output, max_long_edge), preset


# --------------------------------------------------------------------------- #
# 多帧融合降噪（回放截图可选，默认关闭）
# --------------------------------------------------------------------------- #
MULTI_FRAME_COUNT = 11          # 目标帧前后各 5 帧
ECC_MIN_CC = 0.55               # ECC 相关度低于此值视为对齐失败
ECC_MAX_WARP_RATIO = 0.15       # 位移超过画幅 15% 视为对错了内容
ECC_MAX_RESIDUAL = 60.0         # 对齐后平均绝对差（0-255）过大则跳过，防重影


def read_frames_around(
    cap: cv2.VideoCapture,
    t: float,
    fps: float,
    *,
    count: int = MULTI_FRAME_COUNT,
    region: tuple[int, int, int, int] | None = None,
) -> tuple[list[np.ndarray], int]:
    """以 ``t`` 为中心读 ``count`` 帧（强制奇数），返回 (帧列表, 中心帧下标)。

    先裁剪再对齐：ROI 越小 ECC 迭代越快，1080p 全图跑 11 帧会明显卡顿。
    定位用 POS_FRAMES 而非 POS_MSEC——帧号不受时间戳抖动影响；
    个别封装不支持帧号 seek 时再退回毫秒定位。
    """
    count = max(1, int(count) | 1)   # 奇数才有真正的中心帧
    center = round(max(0.0, float(t)) * (fps or 25.0))
    start = max(0, center - count // 2)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > 0:
        start = min(start, max(0, total - count))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    actual = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
    if abs(actual - start) > 1:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0 / (fps or 25.0))

    frames: list[np.ndarray] = []
    for _ in range(count):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if region:
            x, y, w, h = region
            frame_h, frame_w = frame.shape[:2]
            x = min(max(0, x), max(0, frame_w - 1))
            y = min(max(0, y), max(0, frame_h - 1))
            w = min(max(1, w), frame_w - x)
            h = min(max(1, h), frame_h - y)
            frame = frame[y:y + h, x:x + w]
        frames.append(frame)

    if not frames:
        return [], 0
    # 视频开头/结尾可能凑不齐前后各 5 帧，取最靠近目标帧的那帧作参考
    target = center - start
    center_idx = min(range(len(frames)), key=lambda i: abs(i - target))
    return frames, center_idx


def align_and_fuse(
    frames: list[np.ndarray],
    *,
    center: int = 0,
    method: str = "median",
    motion: int | None = None,
    min_cc: float = ECC_MIN_CC,
    max_warp_ratio: float = ECC_MAX_WARP_RATIO,
    max_residual: float = ECC_MAX_RESIDUAL,
) -> tuple[np.ndarray, dict]:
    """把各帧用 ``cv2.findTransformECC`` 对齐到中心帧后融合。

    对齐抛错、相关度过低、位移过大或对齐后残差过大的帧一律跳过：宁可少融合
    几帧，也不能让运动目标在结果里留下重影。返回 (融合帧, 统计信息)。
    """
    if not frames:
        raise ValueError("没有可融合的帧")
    center = min(max(0, int(center)), len(frames) - 1)
    reference = frames[center]
    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    height, width = ref_gray.shape[:2]
    motion = cv2.MOTION_TRANSLATION if motion is None else motion
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)

    aligned = [reference]
    skipped = 0
    for index, frame in enumerate(frames):
        if index == center:
            continue
        if frame.shape[:2] != (height, width):
            skipped += 1
            continue
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            warp = np.eye(2, 3, dtype=np.float32)
            cc, warp = cv2.findTransformECC(ref_gray, gray, warp, motion, criteria)
        except cv2.error:
            skipped += 1
            continue
        if not np.isfinite(cc) or cc < min_cc:
            skipped += 1
            continue
        if (abs(warp[0, 2]) > width * max_warp_ratio or
                abs(warp[1, 2]) > height * max_warp_ratio):
            skipped += 1
            continue
        matched = cv2.warpAffine(
            frame, warp, (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )
        matched_gray = cv2.cvtColor(matched, cv2.COLOR_BGR2GRAY)
        residual = float(np.mean(np.abs(
            matched_gray.astype(np.float32) - ref_gray.astype(np.float32)
        )))
        if residual > max_residual:
            skipped += 1
            continue
        aligned.append(matched)

    if len(aligned) == 1:
        fused, used_method = aligned[0].copy(), "single"
    else:
        stack = np.stack(aligned, axis=0)
        # 中值对运动目标/孤立噪声更稳健；均值只在显式要求时使用
        used_method = "mean" if method == "mean" else "median"
        fused = np.mean(stack, axis=0) if used_method == "mean" else np.median(stack, axis=0)

    stats = {
        "frames_read": len(frames),
        "frames_used": len(aligned),
        "frames_skipped": skipped,
        "method": used_method,
        "motion": "translation" if motion == cv2.MOTION_TRANSLATION else "euclidean",
    }
    return np.clip(fused, 0, 255).astype(np.uint8), stats
