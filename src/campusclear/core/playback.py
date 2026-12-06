"""回放增强：对一段已录像片段做离线增强（取证 / 放大档）。

与实时链路的区别
----------------
- 实时（``realtime`` 档）：要跟得上帧率，用快算法；
- 回放（``forensic`` 档）：不要求实时，用重算法（NL-means / 重 AI），慢慢跑。

本模块把「对一段视频做增强」抽成一个纯函数 ``enhance_clip``，
供 API 的任务队列与命令行工具共用，避免两处逻辑漂移。
"""

from __future__ import annotations

import collections
import logging
import shutil
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..compat import find_ffmpeg, popen_kwargs
from .modes import EnhanceMode, Engine, build_for_mode
from .planner import build_plan
from .quality import QualityAnalyzer

logger = logging.getLogger(__name__)


def resolve_ffmpeg_bin(ffmpeg_bin: str | None = None) -> str:
    """解析本次编码真正可用的 FFmpeg。

    调用方通常传 ``settings.ffmpeg_bin``（尊重 ``CAMPUSCLEAR_FFMPEG`` 覆盖）。
    但测试/精简部署里该值可能指向一个不存在的占位二进制，此时退回项目自带的
    查找逻辑（自带 bin/ → imageio-ffmpeg 内置二进制 → PATH），而不是让整个
    回放任务直接失败。
    """
    if ffmpeg_bin:
        candidate = str(ffmpeg_bin)
        if Path(candidate).is_file() or shutil.which(candidate):
            return candidate
    resolved = find_ffmpeg()
    if not Path(resolved).is_file() and not shutil.which(resolved):
        raise RuntimeError(
            "未找到可用的 FFmpeg，无法编码浏览器可播放的 H.264 MP4；"
            "请设置 CAMPUSCLEAR_FFMPEG 指向 ffmpeg 可执行文件"
        )
    return resolved


class _H264Writer:
    """把增强后的 BGR 帧经 rawvideo 管道交给 FFmpeg，输出标准 H.264 MP4。

    为什么不再用 ``cv2.VideoWriter_fourcc(*"mp4v")``：mp4v（MPEG-4 Part 2）
    在 Chrome / Edge 里没有原生解码器，页面上的 ``<video>`` 只有黑屏；
    H.264 + yuv420p + faststart 才是浏览器通用组合。

    三点实现约束：
    1. stderr 必须持续排空，否则写满管道缓冲后 ffmpeg 会卡死；
    2. yuv420p 要求宽高为偶数，写出前把奇数尺寸对齐；
    3. ``close()`` 必须等 ffmpeg 正常退出并检查返回码，否则「文件已生成但没写完」
       的错误会被静默吞掉。
    """

    def __init__(self, path: str | Path, fps: float, width: int, height: int, ffmpeg_bin: str) -> None:
        self.width = max(2, int(width) - int(width) % 2)
        self.height = max(2, int(height) - int(height) % 2)
        safe_fps = float(fps) if fps and np.isfinite(fps) and fps > 0 else 25.0
        command = [
            ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}", "-r", f"{safe_fps:.3f}",
            "-i", "-",
            "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path),
        ]
        self._stderr: collections.deque[str] = collections.deque(maxlen=50)
        self._proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **popen_kwargs(),
        )
        self._drain_thread = threading.Thread(
            target=self._drain_stderr, args=(self._proc.stderr, self._stderr),
            name="cc-h264-stderr", daemon=True,
        )
        self._drain_thread.start()

    @staticmethod
    def _drain_stderr(stream, buf) -> None:
        if stream is None:
            return
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    buf.append(line)
        except (OSError, ValueError):
            pass

    def _error(self) -> str:
        return "\n".join(self._stderr)[-600:]

    def write(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if (w, h) != (self.width, self.height):
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame)
        try:
            assert self._proc.stdin is not None
            self._proc.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(f"FFmpeg 编码进程提前退出: {exc}\n{self._error()}") from exc

    def close(self) -> None:
        stdin = self._proc.stdin
        if stdin is not None:
            try:
                stdin.close()
            except (BrokenPipeError, OSError):
                pass
        try:
            rc = self._proc.wait(timeout=120)
        except subprocess.TimeoutExpired:  # pragma: no cover - 异常兜底
            self._proc.kill()
            self._proc.wait()
            rc = -9
        self._drain_thread.join(timeout=2)
        if rc != 0:
            raise RuntimeError(f"FFmpeg H.264 编码失败(rc={rc}): {self._error()}")


@dataclass
class ClipResult:
    frames: int = 0
    enhanced_frames: int = 0
    reuse_frames: int = 0
    median_ms: float = 0.0
    p95_ms: float = 0.0
    stage_hits: dict = field(default_factory=dict)
    elapsed_s: float = 0.0

    def as_dict(self) -> dict:
        single = round(1000 / self.median_ms, 2) if self.median_ms else None
        return {
            "frames": self.frames,
            "enhanced_frames": self.enhanced_frames,
            "reuse_frames": self.reuse_frames,
            "median_ms": round(self.median_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "single_route_fps": single,
            "stage_hits": self.stage_hits,
            "elapsed_s": round(self.elapsed_s, 1),
        }


def enhance_clip(
    input_path: str | Path,
    output_path: str | Path,
    *,
    mode: EnhanceMode | str = EnhanceMode.FORENSIC,
    engine: Engine | str = Engine.AUTO,
    models_dir: str | Path | None = None,
    scale: int | None = None,
    region: str | None = None,
    start: float | None = None,
    end: float | None = None,
    max_frames: int | None = None,
    progress_cb=None,
    ffmpeg_bin: str | None = None,
) -> ClipResult:
    """对视频片段做离线增强，写出 ``output_path``（浏览器可播的 H.264 MP4）。"""
    mode = EnhanceMode(mode)
    encoder_bin = resolve_ffmpeg_bin(ffmpeg_bin)
    enhancer, policy, _info = build_for_mode(mode, models_dir=models_dir, engine=engine)
    if scale is not None:
        policy.base_scale = scale

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"打不开视频: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if start:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)

    analyzer = QualityAnalyzer()
    box = [int(v) for v in region.split(",")] if region else None

    writer: _H264Writer | None = None
    result = ClipResult()
    times: list[float] = []
    prev = None
    t_begin = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if end and t > end:
                break
            if max_frames and result.frames >= max_frames:
                break
            if box:
                x, y, w, h = box
                frame = frame[y : y + h, x : x + w]

            quality = analyzer.analyze(frame)
            plan = build_plan(quality, policy)
            if plan.reuse_previous and prev is not None:
                output = prev
                result.reuse_frames += 1
            else:
                t0 = time.perf_counter()
                output = enhancer.enhance(frame, plan)
                times.append((time.perf_counter() - t0) * 1000)
                result.enhanced_frames += 1
            for stage in plan.stages():
                result.stage_hits[stage] = result.stage_hits.get(stage, 0) + 1
            prev = output

            if writer is None:
                h, w = output.shape[:2]
                writer = _H264Writer(output_path, fps, w, h, encoder_bin)
            writer.write(output)
            result.frames += 1
            if progress_cb:
                progress_cb(result.frames)
    finally:
        # 异常路径也要关管道、等 ffmpeg 落盘，否则会留下孤儿进程和半个 MP4
        cap.release()
        if writer is not None:
            writer.close()

    result.elapsed_s = time.perf_counter() - t_begin
    if times:
        result.median_ms = statistics.median(times)
        result.p95_ms = sorted(times)[max(0, int(len(times) * 0.95) - 1)]
    if result.frames == 0:
        raise RuntimeError("没有处理任何帧（区间为空或视频损坏）")
    return result
