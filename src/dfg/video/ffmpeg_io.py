"""Streaming ffmpeg/ffprobe wrapper with exact frame-count preservation and cleanup."""

from __future__ import annotations

import contextlib
import json
import math
import subprocess
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class VideoMetadata:
    """Normalized metadata parsed from an ffprobe JSON payload."""

    path: Path
    width: int
    height: int
    fps: float
    r_frame_rate: str
    nb_frames: int | None
    codec_name: str
    pix_fmt: str | None
    has_audio: bool
    duration_sec: float | None
    raw_video_stream: dict[str, Any]


def parse_frame_rate(rate_str: str | None) -> float:
    """Parse an ffprobe rational or scalar frame rate string (e.g. '24000/1001') into FPS."""
    if not rate_str or not isinstance(rate_str, str):
        raise ValueError(f"Invalid frame rate value: {rate_str!r}")
    text = rate_str.strip()
    if "/" in text:
        parts = text.split("/", maxsplit=1)
        try:
            num = float(parts[0])
            den = float(parts[1])
        except ValueError as exc:
            raise ValueError(f"Invalid rational frame rate: {rate_str!r}") from exc
        if den <= 0.0 or num <= 0.0 or not math.isfinite(num / den):
            raise ValueError(f"Non-positive frame rate: {rate_str!r}")
        return num / den
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"Invalid scalar frame rate: {rate_str!r}") from exc
    if val <= 0.0 or not math.isfinite(val):
        raise ValueError(f"Non-positive frame rate: {rate_str!r}")
    return val


def _parse_optional_float(raw_value: Any) -> float | None:
    if isinstance(raw_value, (int, float)) and not isinstance(raw_value, bool):
        val = float(raw_value)
        return val if math.isfinite(val) else None
    if isinstance(raw_value, str) and raw_value.strip() and raw_value.strip().upper() != "N/A":
        try:
            val = float(raw_value)
        except ValueError:
            return None
        return val if math.isfinite(val) else None
    return None


def _parse_optional_positive_int(raw_value: Any) -> int | None:
    if isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, int):
        return raw_value if raw_value > 0 else None
    if isinstance(raw_value, str) and raw_value.strip().isdigit():
        val = int(raw_value.strip())
        return val if val > 0 else None
    return None


def run_ffprobe_raw(
    video_path: str | Path,
    timeout: float = 15.0,
) -> tuple[Path, dict[str, Any], bool, float | None]:
    """Run ffprobe on a video file and return (resolved_path, video_stream, has_audio, duration)."""
    path = Path(video_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe binary not found in PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffprobe timed out probing {video_path}") from exc

    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"ffprobe failed on {video_path}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from ffprobe: {exc}") from exc

    streams = payload.get("streams") or []
    video_stream = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"),
        None,
    )
    if video_stream is None:
        raise ValueError(f"No video stream found in {video_path}")

    has_audio = any(isinstance(s, dict) and s.get("codec_type") == "audio" for s in streams)
    fmt = payload.get("format")
    duration_sec = _parse_optional_float(fmt.get("duration") if isinstance(fmt, dict) else None)
    return path, video_stream, has_audio, duration_sec


def probe_video(video_path: str | Path, timeout: float = 15.0) -> VideoMetadata:
    """Probe a video file and return validated normalized VideoMetadata."""
    path, stream, has_audio, duration_sec = run_ffprobe_raw(video_path, timeout=timeout)

    width = _parse_optional_positive_int(stream.get("width"))
    height = _parse_optional_positive_int(stream.get("height"))
    if width is None or height is None:
        raise ValueError(f"Video stream in {video_path} is missing valid width/height: {stream!r}")

    rate_str = str(stream.get("r_frame_rate") or "")
    fps: float | None = None
    for candidate in (rate_str, str(stream.get("avg_frame_rate") or "")):
        if candidate:
            try:
                fps = parse_frame_rate(candidate)
                rate_str = candidate
                break
            except ValueError:
                continue
    if fps is None:
        raise ValueError(
            f"Video stream in {video_path} has invalid frame rates "
            f"(r_frame_rate={stream.get('r_frame_rate')!r}, "
            f"avg_frame_rate={stream.get('avg_frame_rate')!r})"
        )

    nb_frames = _parse_optional_positive_int(stream.get("nb_frames"))
    codec_name = str(stream.get("codec_name") or "unknown")
    pix_fmt_raw = stream.get("pix_fmt")
    pix_fmt = str(pix_fmt_raw) if pix_fmt_raw else None
    return VideoMetadata(
        path=path,
        width=width,
        height=height,
        fps=fps,
        r_frame_rate=rate_str,
        nb_frames=nb_frames,
        codec_name=codec_name,
        pix_fmt=pix_fmt,
        has_audio=has_audio,
        duration_sec=duration_sec,
        raw_video_stream=stream,
    )


class _FFmpegProcess:
    """Manage an ffmpeg subprocess while continuously draining stderr on a daemon thread."""

    def __init__(
        self,
        cmd: list[str],
        *,
        stdin: int | None,
        stdout: int | None,
        bufsize: int,
    ) -> None:
        self._stderr_chunks: list[bytes] = []
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdin=stdin,
                stdout=stdout,
                stderr=subprocess.PIPE,
                bufsize=bufsize,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg binary not found in PATH") from exc

        assert self.proc.stderr is not None
        self._stderr_pipe = self.proc.stderr
        self._drain_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._drain_thread.start()

    def _drain_stderr(self) -> None:
        try:
            with contextlib.suppress(OSError, ValueError):
                for chunk in iter(lambda: self._stderr_pipe.read(4096), b""):
                    self._stderr_chunks.append(chunk)
        finally:
            with contextlib.suppress(OSError, ValueError):
                self._stderr_pipe.close()

    def finish(self, *, terminate_if_alive: bool = False) -> tuple[int, str]:
        """Wait for (or terminate) ffmpeg and return (returncode, stderr_text)."""
        if terminate_if_alive and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        else:
            self.proc.wait()
        self._drain_thread.join(timeout=2.0)
        chunks = list(self._stderr_chunks)
        stderr_text = b"".join(chunks).decode("utf-8", errors="replace").strip()
        return int(self.proc.returncode or 0), stderr_text


def _build_atempo_filter(tempo: float) -> str:
    """Build an ffmpeg atempo filter chain within FFmpeg's per-filter [0.5, 100.0] range."""
    if not math.isfinite(tempo) or tempo <= 0.0:
        raise ValueError(f"audio_tempo must be finite and > 0; got {tempo}")
    factors: list[float] = []
    remaining = float(tempo)
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    factors.append(remaining)
    return ",".join(f"atempo={f:.6g}" for f in factors)


def _to_rgb24_frame(frame: np.ndarray | torch.Tensor, height: int, width: int) -> np.ndarray:
    """Convert uint8/float32 numpy or torch frame into contiguous uint8 (H, W, 3) RGB."""
    if isinstance(frame, torch.Tensor):
        t = frame.detach().cpu()
        if t.ndim == 3 and t.shape[0] == 3 and t.shape[1:] == (height, width):
            t = t.permute(1, 2, 0)
        elif t.ndim != 3 or t.shape != (height, width, 3):
            raise ValueError(
                f"Expected frame tensor shape (3,{height},{width}) or ({height},{width},3); got {tuple(t.shape)}"
            )
        if t.dtype == torch.uint8:
            arr = t.numpy()
        else:
            arr = (t.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
        return np.ascontiguousarray(arr)

    arr = np.asarray(frame)
    if arr.shape != (height, width, 3):
        raise ValueError(f"Expected frame array shape ({height}, {width}, 3); got {arr.shape}")
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    arr_f = np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0)
    return np.ascontiguousarray(np.rint(arr_f * 255.0).astype(np.uint8))


class VideoFrameReader:
    """Streaming RGB24 frame reader backed by an ffmpeg decode subprocess."""

    def __init__(self, video_path: str | Path, *, as_float: bool = False) -> None:
        self.meta = probe_video(video_path)
        self.as_float = as_float
        self.frames_read = 0
        self._frame_bytes = self.meta.width * self.meta.height * 3
        self._ff: _FFmpegProcess | None = None
        self._eof_reached = False
        self._closed = False
        self._iterated = False

    def __enter__(self) -> VideoFrameReader:
        self._open()
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        # Check decoder return code only if caller drained stream naturally without exceptions.
        self.close(raise_on_error=(exc_type is None and self._eof_reached))

    def _open(self) -> None:
        if self._ff is not None:
            return
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-noautorotate",
            "-i",
            str(self.meta.path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        self._ff = _FFmpegProcess(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            bufsize=max(self._frame_bytes * 2, 1024 * 1024),
        )

    def __iter__(self) -> Iterator[np.ndarray]:
        if self._closed:
            raise RuntimeError("Cannot iterate over a closed VideoFrameReader")
        if self._iterated:
            raise RuntimeError("VideoFrameReader cannot be iterated multiple times")
        self._iterated = True
        if self._ff is None:
            self._open()
        assert self._ff is not None and self._ff.proc.stdout is not None
        h, w = self.meta.height, self.meta.width
        stdout = self._ff.proc.stdout
        failed_in_loop = False

        try:
            while True:
                raw = stdout.read(self._frame_bytes)
                if not raw:
                    self._eof_reached = True
                    break
                if len(raw) != self._frame_bytes:
                    raise RuntimeError(
                        f"Truncated frame in ffmpeg decode stream for {self.meta.path}: "
                        f"expected {self._frame_bytes} bytes, got {len(raw)}"
                    )
                self.frames_read += 1
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy()
                if self.as_float:
                    yield arr.astype(np.float32) / 255.0
                else:
                    yield arr
        except BaseException:
            failed_in_loop = True
            raise
        finally:
            self.close(raise_on_error=(not failed_in_loop and self._eof_reached))

    def close(self, *, raise_on_error: bool = False) -> None:
        """Close subprocess pipes and wait for ffmpeg exit."""
        if self._closed:
            return
        self._closed = True
        ff = self._ff
        if ff is None:
            return
        if ff.proc.stdout is not None and not ff.proc.stdout.closed:
            with contextlib.suppress(OSError, ValueError):
                ff.proc.stdout.close()
        rc, err_msg = ff.finish(terminate_if_alive=not self._eof_reached)
        if raise_on_error and rc != 0:
            raise RuntimeError(
                f"ffmpeg decode failed with exit code {rc} for {self.meta.path}: {err_msg}"
            )


class VideoFrameWriter:
    """Streaming RGB24 frame encoder backed by an ffmpeg subprocess."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        width: int,
        height: int,
        fps: float,
        codec: str = "libx264",
        crf: int = 18,
        pix_fmt: str = "yuv420p",
        preset: str = "medium",
        audio_source: str | Path | None = None,
        audio_tempo: float | None = None,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"Frame dimensions must be positive; got ({width}, {height})")
        if fps <= 0.0 or not math.isfinite(fps):
            raise ValueError(f"fps must be finite and positive; got {fps}")
        if not 0 <= crf <= 51:
            raise ValueError(f"crf must be in [0, 51]; got {crf}")
        if codec not in {"libx264", "libx265", "h264_nvenc"}:
            raise ValueError(f"Unsupported video codec {codec!r}")

        self.output_path = Path(output_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.codec = codec
        self.crf = int(crf)
        self.pix_fmt = pix_fmt
        self.preset = preset
        needs_even_pad = self.pix_fmt in {"yuv420p", "yuvj420p", "yuv420p10le", "nv12"}
        self._needs_even_pad = needs_even_pad and (self.width % 2 != 0 or self.height % 2 != 0)
        self.encoded_width = self.width + (self.width % 2 if needs_even_pad else 0)
        self.encoded_height = self.height + (self.height % 2 if needs_even_pad else 0)
        self.audio_source = Path(audio_source) if audio_source is not None else None
        self.audio_tempo = audio_tempo
        self.frames_written = 0

        self._ff: _FFmpegProcess | None = None
        self._closed = False

    def __enter__(self) -> VideoFrameWriter:
        self._open()
        return self

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close(raise_on_error=(exc_type is None))

    def _open(self) -> None:
        if self._ff is not None:
            return
        attach_audio = False
        if self.audio_source is not None and self.audio_tempo is not None:
            audio_meta = probe_video(self.audio_source)
            attach_audio = audio_meta.has_audio

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        fps_str = f"{self.fps:.8g}"
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            fps_str,
            "-i",
            "pipe:0",
        ]

        if attach_audio and self.audio_source is not None:
            cmd.extend(["-i", str(self.audio_source), "-map", "0:v:0", "-map", "1:a:0"])

        if self._needs_even_pad:
            cmd.extend(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])

        quality_flag = "-cq" if self.codec == "h264_nvenc" else "-crf"
        cmd.extend(
            [
                "-fps_mode",
                "passthrough",
                "-c:v",
                self.codec,
                quality_flag,
                str(self.crf),
                "-preset",
                self.preset,
                "-pix_fmt",
                self.pix_fmt,
            ]
        )

        if attach_audio and self.audio_tempo is not None:
            atempo_filter = _build_atempo_filter(self.audio_tempo)
            cmd.extend(["-filter:a", f"{atempo_filter},apad", "-c:a", "aac", "-shortest"])

        cmd.extend(["-movflags", "+faststart", str(self.output_path)])

        self._ff = _FFmpegProcess(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            bufsize=max(self.width * self.height * 3 * 2, 1024 * 1024),
        )

    def write_frame(self, frame: np.ndarray | torch.Tensor) -> None:
        """Encode a single RGB frame (uint8 HWC or float [0,1] HWC/CHW)."""
        if self._closed:
            raise RuntimeError("Cannot write to a closed VideoFrameWriter")
        if self._ff is None:
            self._open()
        assert self._ff is not None and self._ff.proc.stdin is not None

        rgb24 = _to_rgb24_frame(frame, self.height, self.width)
        try:
            self._ff.proc.stdin.write(rgb24.tobytes())
        except BrokenPipeError as exc:
            self.close(raise_on_error=True)
            raise RuntimeError(f"ffmpeg encoder pipe broke writing {self.output_path}") from exc
        self.frames_written += 1

    def close(self, *, raise_on_error: bool = True) -> None:
        """Flush stdin, close pipes, and verify encoder exit status."""
        if self._closed:
            return
        self._closed = True
        ff = self._ff
        if ff is None:
            return
        if not raise_on_error:
            if ff.proc.stdin is not None and not ff.proc.stdin.closed:
                with contextlib.suppress(OSError, ValueError):
                    ff.proc.stdin.close()
            ff.finish(terminate_if_alive=True)
            return

        if ff.proc.stdin is not None and not ff.proc.stdin.closed:
            with contextlib.suppress(BrokenPipeError, OSError, ValueError):
                ff.proc.stdin.flush()
            with contextlib.suppress(BrokenPipeError, OSError, ValueError):
                ff.proc.stdin.close()
        rc, err_msg = ff.finish(terminate_if_alive=False)
        if rc != 0:
            raise RuntimeError(
                f"ffmpeg encode failed with exit code {rc} for {self.output_path}: {err_msg}"
            )
