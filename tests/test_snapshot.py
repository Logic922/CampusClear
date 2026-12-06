"""截图增强（单帧按预设增强）测试。"""
from __future__ import annotations

import numpy as np

from campusclear.core.snapshot import (
    PRESET_MAP, align_and_fuse, enhance_still, limit_long_edge, list_presets,
    read_frames_around,
)


def _frame(w=60, h=40):
    return (np.random.default_rng(0).random((h, w, 3)) * 255).astype("uint8")


def test_presets_present():
    keys = {p["key"] for p in list_presets()}
    assert {"light", "standard", "sr2", "sr4", "forensic"} <= keys


def test_light_preset_keeps_size():
    frame = _frame()
    out, preset = enhance_still(frame, "light")
    assert preset.key == "light"
    assert out.shape == frame.shape


def test_sr2_preset_outputs_two_x():
    """超分 2× 必须真的输出 2×（即便底层 ONNX 模型是 4×）。"""
    frame = _frame(60, 40)
    out, _ = enhance_still(frame, "sr2")
    assert (out.shape[1], out.shape[0]) == (120, 80)


def test_sr4_preset_outputs_four_x():
    frame = _frame(60, 40)
    out, _ = enhance_still(frame, "sr4")
    assert (out.shape[1], out.shape[0]) == (240, 160)


def test_unknown_preset_falls_back_to_standard():
    out, preset = enhance_still(_frame(), "no-such-preset")
    assert preset.key == "standard"
    assert out.dtype == np.uint8


def test_all_presets_produce_valid_frames():
    frame = _frame(48, 32)
    for key in PRESET_MAP:
        out, _ = enhance_still(frame, key)
        assert out.dtype == np.uint8 and out.size > 0


def test_forensic_preset_uses_only_ai_sr_at_2x():
    """取证档不能叠加传统降噪/去模糊（双重涂抹 = 油画感），默认倍率为 2。"""
    preset = PRESET_MAP["forensic"]
    assert preset.key == "forensic"
    assert preset.sr is True and preset.scale == 2
    assert preset.denoise is False and preset.deblur is False


def test_limit_long_edge_caps_without_upscaling():
    """输出保护：长边超 2560 才缩，且只缩不放。"""
    capped = limit_long_edge(_frame(3000, 1000), 2560)
    assert max(capped.shape[:2]) == 2560
    small = _frame(100, 80)
    assert limit_long_edge(small, 2560) is small


# --------------------------------------------------------------------------- #
# 多帧融合降噪
# --------------------------------------------------------------------------- #
def _textured(w=200, h=160):
    """带足够纹理的帧：ECC 需要非零梯度才能收敛。"""
    yy, xx = np.mgrid[0:h, 0:w]
    frame = np.zeros((h, w, 3), np.uint8)
    frame[..., 0] = (xx * 1.3 + yy * 0.7) % 256
    frame[..., 1] = (80 + 60 * np.sin(xx / 12)) % 256
    frame[..., 2] = (100 + 50 * np.cos(yy / 9)) % 256
    return frame


def test_align_and_fuse_skips_unalignable_frame():
    """平移帧应被对齐纳入，随机噪声帧（残差过大）必须跳过以防重影。"""
    import cv2

    ref = _textured()
    shifted = cv2.warpAffine(ref, np.float32([[1, 0, 3], [0, 1, -2]]), (200, 160))
    noise = np.random.default_rng(1).integers(0, 256, (160, 200, 3), dtype=np.uint8)

    fused, stats = align_and_fuse([ref, shifted, noise], center=0)
    assert stats["frames_read"] == 3
    assert stats["frames_used"] == 2 and stats["frames_skipped"] == 1
    assert stats["method"] == "median" and stats["motion"] == "translation"
    assert fused.shape == ref.shape and fused.dtype == np.uint8


def test_align_and_fuse_single_frame_passthrough():
    ref = _textured()
    fused, stats = align_and_fuse([ref], center=0)
    assert stats["frames_used"] == 1 and stats["method"] == "single"
    assert np.array_equal(fused, ref)


def test_read_frames_around_crops_before_alignment(tmp_path):
    """以 t 为中心取 11 帧；传 region 时每帧先裁剪。"""
    import cv2

    clip = tmp_path / "window.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (120, 90))
    assert writer.isOpened()
    for i in range(30):
        writer.write(np.full((90, 120, 3), 30 + i * 5, np.uint8))
    writer.release()

    cap = cv2.VideoCapture(str(clip))
    try:
        frames, center = read_frames_around(cap, 1.0, 10.0, region=(10, 10, 40, 30))
        assert len(frames) == 11
        assert all(f.shape == (30, 40, 3) for f in frames)
        assert center == 5
    finally:
        cap.release()
