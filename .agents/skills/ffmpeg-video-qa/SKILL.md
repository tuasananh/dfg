---
name: ffmpeg-video-qa
description: >-
  Validates 4x frame counts, ffprobe stream metadata, tiling blending, and scene-cut handling.
  Use when implementing, testing, or reviewing ffmpeg/ffprobe video I/O, 4x slow-mo
  frame counting, spatial tiling seams, or scene-cut handling.
---

# FFmpeg Video & Tiling QA Runbook

## 1. Exact 4x Frame Count Invariants
- Given $N \ge 2$ input frames (`I_0 .. I_{N-1}`):
  - There are $N - 1$ inter-frame intervals.
  - Each interval produces 3 intermediate frames (`t = 0.25, 0.50, 0.75`).
  - Total output frames = $N + 3(N - 1) = 4N - 3$.
- In default 4x slow-mo mode, `output_fps == input_fps`, so output duration scales cleanly by `(4N - 3) / N ≈ 4x`.

## 2. `ffprobe` Verification Command
Verify any generated MP4 is valid, playable (`yuv420p`), and matches expected stream properties:
```bash
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames \
  -show_entries format=duration -of json <video.mp4>
```

## 3. Tiling & Scene-Cut Checks
- Check overlapping tile blending weights sum to `1.0` everywhere (including outer image borders and corners—never divide by zero or dim border pixels).
- Verify abrupt scene cuts suppress interpolation (no ghosted cross-fades across cuts).
- Verify subprocess pipes (`stdin`/`stdout`) always close cleanly in `try/finally` blocks even when mid-stream errors occur.
