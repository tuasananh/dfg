"""Unified CLI entrypoint for Deep Frame Generation (dfg)."""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
import yaml
from rich.console import Console
from rich.table import Table

from dfg import __version__
from dfg.config import SUPPORTED_ARCHS, VALID_CONTEXT_FRAMES, is_strict_int

app = typer.Typer(
    name="dfg",
    help="Deep Frame Generation (dfg): 4x slow-motion VFI across FLAVR, IFNet, and EMA-VFI.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)
_SCI_FLOAT_RE = re.compile(r"^[+-]?\d+(?:\.\d*)?[eE][+-]?\d+$")
_VALID_SPLITS = ("train", "val", "test")


def _fail(message: str, code: int = 1) -> typer.Exit:
    """Print an error message to stderr and return a non-zero Typer exit exception."""
    err_console.print(f"[bold red]Error:[/bold red] {message}")
    return typer.Exit(code=code)


@contextlib.contextmanager
def _guarded_cli() -> Iterator[None]:
    """Convert operational errors and Ctrl+C cleanly into styled CLI exits."""
    try:
        yield
    except (typer.BadParameter, typer.Exit):
        raise
    except KeyboardInterrupt as exc:
        err_console.print("\n[yellow]Operation cancelled by user.[/yellow]")
        raise typer.Exit(code=130) from exc
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        raise _fail(str(exc)) from exc


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise _fail(f"{label} file not found: {path}")
    return path


def _require_checkpoint_spec(path: Path, label: str = "Checkpoint") -> Path:
    from dfg.models import is_film_alias

    if is_film_alias(path):
        return path
    return _require_file(path, label)


def _parse_override_value(raw_val: str) -> Any:
    """Parse CLI override value via YAML while preserving scientific-notation floats (e.g. 1e-4)."""
    parsed = yaml.safe_load(raw_val)
    if isinstance(parsed, str) and raw_val.strip() == parsed and _SCI_FLOAT_RE.match(parsed):
        return float(parsed)
    return parsed


def _parse_overrides(
    raw_overrides: list[str] | None,
    *,
    epochs: int | None = None,
    batch_size: int | None = None,
    output_dir: Path | None = None,
    manifest: Path | None = None,
    patch_size: int | None = None,
) -> dict[str, Any]:
    """Parse `--override key=val` arguments plus typed CLI shortcut flags."""
    overrides: dict[str, Any] = {}
    for entry in raw_overrides or []:
        if "=" not in entry:
            raise typer.BadParameter(
                f"Invalid override {entry!r}; expected key=value syntax (e.g. train.lr=1e-4)."
            )
        key, raw_val = entry.split("=", 1)
        clean_key = key.strip()
        if not clean_key:
            raise typer.BadParameter(f"Invalid override {entry!r}; key before '=' cannot be empty.")
        try:
            parsed_val = _parse_override_value(raw_val)
        except yaml.YAMLError as exc:
            raise typer.BadParameter(
                f"Failed to parse value {raw_val!r} for override {clean_key!r}: {exc}"
            ) from exc
        overrides[clean_key] = parsed_val

    if epochs is not None:
        overrides["train.epochs"] = epochs
    if batch_size is not None:
        overrides["train.batch_size"] = batch_size
    if output_dir is not None:
        overrides["train.output_dir"] = str(output_dir)
    if manifest is not None:
        overrides["data.manifest_path"] = str(manifest)
    if patch_size is not None:
        overrides["data.patch_size"] = patch_size
    return overrides


def _validate_eval_options(
    lpips_net: str,
    profile_hw: tuple[int, int],
    split: str,
) -> Literal["vgg", "alex"]:
    """Validate shared evaluation flags across `eval` and `compare`."""
    clean_split = split.strip().lower()
    if clean_split not in _VALID_SPLITS:
        raise typer.BadParameter(f"--split must be one of {_VALID_SPLITS}; got {split!r}.")
    backbone = lpips_net.strip().lower()
    if backbone not in {"vgg", "alex"}:
        raise typer.BadParameter(f"--lpips-net must be 'vgg' or 'alex'; got {lpips_net!r}.")
    if profile_hw[0] <= 0 or profile_hw[1] <= 0:
        raise typer.BadParameter(f"--profile-hw dimensions must be positive; got {profile_hw}.")
    return backbone  # type: ignore[return-value]


def _validate_eval_temporal_stride(temporal_stride: int | None) -> None:
    """Validate optional CLI --temporal-stride override for evaluation commands."""
    if temporal_stride is not None and (temporal_stride < 4 or temporal_stride % 4 != 0):
        raise typer.BadParameter(
            f"--temporal-stride must be a positive multiple of 4; got {temporal_stride}."
        )


def _print_eval_table(title: str, results: list[Any]) -> None:
    """Print sorted `EvalMetrics` summaries as a formatted Rich table."""
    table = Table(title=title)
    for col in (
        "Arch",
        "K",
        "Params(M)",
        "GMACs",
        "PSNR",
        "SSIM",
        "LPIPS",
        "Flicker",
        "Lat(ms)",
        "4xFPS",
        "VRAM(MB)",
    ):
        table.add_column(col, justify="right" if col != "Arch" else "left")

    for row in sorted(results, key=lambda m: float(m.psnr), reverse=True):
        lpips_str = f"{row.lpips:.4f}" if row.lpips == row.lpips else "nan"
        gmacs_str = f"{row.gmacs:.2f}" if float(row.gmacs) > 0.0 else "N/A"
        table.add_row(
            str(row.arch),
            str(row.context_frames),
            f"{row.params_m:.3f}",
            gmacs_str,
            f"{row.psnr:.3f}",
            f"{row.ssim:.4f}",
            lpips_str,
            f"{row.temporal_flicker:.5f}",
            f"{row.latency_ms_per_interval:.2f}",
            f"{row.output_fps_4x:.2f}",
            f"{row.peak_vram_mb:.1f}",
        )
    console.print(table)


@app.callback()
def main_callback() -> None:
    """Deep Frame Generation (dfg) command group."""


@app.command()
def version() -> None:
    """Print dfg package version."""
    typer.echo(f"dfg {__version__}")


@app.command()
def mcp() -> None:
    """Run the dfg-lab MCP server over stdio."""
    from dfg.mcp_server import main as run_mcp_server

    run_mcp_server()


@app.command("prepare-synthetic")
def prepare_synthetic(
    out_dir: Annotated[Path, typer.Option(help="Output dataset directory.")] = Path(
        "data/synthetic_smoke"
    ),
    num_train: Annotated[int, typer.Option(min=1, help="Number of training synthetic clips.")] = 12,
    num_val: Annotated[int, typer.Option(min=0, help="Number of validation synthetic clips.")] = 4,
    num_test: Annotated[int, typer.Option(min=0, help="Number of test synthetic clips.")] = 4,
    num_frames: Annotated[
        int, typer.Option(min=13, help="Frames per high-FPS synthetic clip.")
    ] = 49,
    height: Annotated[int, typer.Option(min=64, help="Clip height in pixels.")] = 256,
    width: Annotated[int, typer.Option(min=64, help="Clip width in pixels.")] = 256,
    seed: Annotated[int, typer.Option(help="Random seed for motion trajectories.")] = 42,
) -> None:
    """Generate a clip-split synthetic moving-texture benchmark dataset and manifest."""
    from dfg.data.prepare import generate_synthetic_dataset

    with _guarded_cli():
        manifest_path = generate_synthetic_dataset(
            out_dir=out_dir,
            num_train=num_train,
            num_val=num_val,
            num_test=num_test,
            num_frames=num_frames,
            height=height,
            width=width,
            seed=seed,
        )
    console.print(
        f"[bold green]Synthetic dataset ready:[/bold green] {manifest_path} "
        f"(train={num_train}, val={num_val}, test={num_test}, frames={num_frames}, {width}x{height})"
    )


def _validate_frame_extraction_args(
    frame_format: str, jpeg_quality: int, max_frames_per_clip: int | None, min_frames: int
) -> Literal["jpg", "png"]:
    fmt = frame_format.strip().lower()
    if fmt not in {"jpg", "png"}:
        raise typer.BadParameter(f"--frame-format must be 'jpg' or 'png'; got {frame_format!r}.")
    if max_frames_per_clip is not None and max_frames_per_clip < min_frames:
        raise typer.BadParameter(
            f"--max-frames-per-clip ({max_frames_per_clip}) must be >= --min-frames ({min_frames})."
        )
    if not (1 <= jpeg_quality <= 31):
        raise typer.BadParameter(f"--jpeg-quality must be in [1, 31]; got {jpeg_quality}.")
    return fmt  # type: ignore[return-value]


@app.command("prepare-mp4")
def prepare_mp4(
    source: Annotated[
        Path, typer.Argument(help="Input MP4 file or directory of high-FPS MP4 clips.")
    ],
    out_dir: Annotated[Path, typer.Option(help="Output clip-split dataset directory.")] = Path(
        "data/custom_clips"
    ),
    val_ratio: Annotated[
        float, typer.Option(min=0.0, max=0.5, help="Fraction of clips for val.")
    ] = 0.15,
    test_ratio: Annotated[
        float, typer.Option(min=0.0, max=0.5, help="Fraction of clips for test.")
    ] = 0.15,
    seed: Annotated[int, typer.Option(help="Deterministic split seed.")] = 42,
    min_frames: Annotated[int, typer.Option(min=5, help="Minimum frames per clip directory.")] = 13,
    frame_format: Annotated[
        str, typer.Option(help="Extracted frame image format: 'jpg' (fast/compact) or 'png'.")
    ] = "jpg",
    jpeg_quality: Annotated[
        int, typer.Option(min=1, max=31, help="FFmpeg -q:v quality for JPG (1=best, 31=lowest).")
    ] = 2,
    max_frames_per_clip: Annotated[
        int | None,
        typer.Option(min=5, help="Optional cap on extracted frames per clip to save disk space."),
    ] = None,
) -> None:
    """Extract custom MP4 clip(s) into clip-level train/val/test image sequences and manifest."""
    from dfg.data.prepare import prepare_from_mp4

    if not source.exists():
        raise _fail(f"MP4 source path not found: {source}")
    fmt = _validate_frame_extraction_args(
        frame_format, jpeg_quality, max_frames_per_clip, min_frames
    )
    with _guarded_cli():
        manifest_path = prepare_from_mp4(
            source=source,
            out_dir=out_dir,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            min_frames=min_frames,
            frame_format=fmt,
            jpeg_quality=jpeg_quality,
            max_frames_per_clip=max_frames_per_clip,
        )
    console.print(f"[bold green]MP4 dataset manifest ready:[/bold green] {manifest_path}")


@app.command("prepare-dataset")
def prepare_dataset(
    name: Annotated[str, typer.Argument(help="Benchmark dataset name: 'gopro' or 'adobe240'.")],
    out_dir: Annotated[Path, typer.Option(help="Output dataset directory.")] = Path(
        "data/datasets"
    ),
    archive_path: Annotated[
        Path | None, typer.Option(help="Optional pre-downloaded zip archive/folder path.")
    ] = None,
    seed: Annotated[int, typer.Option(help="Deterministic clip-split seed.")] = 42,
    min_frames: Annotated[int, typer.Option(min=5, help="Minimum frames per sequence.")] = 13,
    frame_format: Annotated[
        str,
        typer.Option(help="Extracted frame image format for video datasets: 'jpg' or 'png'."),
    ] = "jpg",
    jpeg_quality: Annotated[
        int, typer.Option(min=1, max=31, help="FFmpeg -q:v quality for JPG (1=best, 31=lowest).")
    ] = 2,
    max_frames_per_clip: Annotated[
        int | None,
        typer.Option(min=5, help="Optional cap on extracted frames per video clip."),
    ] = None,
) -> None:
    """Download/extract GoPro or Adobe240 and produce a clip-isolated manifest.json."""
    from dfg.data.prepare import download_and_prepare_dataset

    key = name.strip().lower()
    if key not in {"gopro", "adobe240"}:
        raise typer.BadParameter(f"Dataset must be 'gopro' or 'adobe240'; got {name!r}.")
    if archive_path is not None and not archive_path.exists():
        raise _fail(f"Archive path not found: {archive_path}")
    fmt = _validate_frame_extraction_args(
        frame_format, jpeg_quality, max_frames_per_clip, min_frames
    )

    with _guarded_cli():
        manifest_path = download_and_prepare_dataset(
            name=key,  # type: ignore[arg-type]
            out_dir=out_dir,
            archive_path=archive_path,
            seed=seed,
            min_frames=min_frames,
            frame_format=fmt,
            jpeg_quality=jpeg_quality,
            max_frames_per_clip=max_frames_per_clip,
        )
    console.print(f"[bold green]{key.upper()} manifest ready:[/bold green] {manifest_path}")


def _clamp_warmup_epochs(
    config: Path,
    overrides: dict[str, Any],
    *,
    epochs_flag: int | None,
) -> None:
    """Clamp inherited `warmup_epochs` if CLI `--epochs` is smaller than base warmup."""
    from dfg.config import expand_dot_overrides, merge_raw_config

    raw_merged = merge_raw_config(config, overrides or None)
    expanded = expand_dot_overrides(overrides) if overrides else {}
    train_ov = expanded.get("train", {}) if isinstance(expanded.get("train"), dict) else {}
    train_merged = raw_merged.get("train", {}) if isinstance(raw_merged.get("train"), dict) else {}
    epochs_overridden = epochs_flag is not None or "epochs" in train_ov
    warmup_overridden = "warmup_epochs" in train_ov
    merged_epochs = train_merged.get("epochs")
    merged_warmup = train_merged.get("warmup_epochs")
    if (
        epochs_overridden
        and not warmup_overridden
        and is_strict_int(merged_epochs)
        and is_strict_int(merged_warmup)
        and merged_warmup > merged_epochs
        and merged_epochs >= 1
    ):
        clamped_warmup = max(0, merged_epochs - 1)
        overrides["train.warmup_epochs"] = clamped_warmup
        console.print(
            f"[yellow]Notice:[/yellow] Clamped inherited train.warmup_epochs "
            f"({merged_warmup} -> {clamped_warmup}) to fit epochs={merged_epochs}."
        )


def _format_continue_hint(
    *,
    next_epoch: int,
    last_checkpoint: Path,
    fresh: bool,
    resume: Path | None,
) -> str:
    """Build an accurate CLI continuation instruction matching the flags used."""
    if fresh:
        return f"Re-run without --fresh to continue from Epoch {next_epoch}."
    if resume is not None and resume.resolve() != last_checkpoint.resolve():
        return (
            f"Re-run without --resume (or with --resume {last_checkpoint}) "
            f"to continue from Epoch {next_epoch}."
        )
    return f"Re-run the same command to continue from Epoch {next_epoch}."


def _render_train_result(result: Any, *, fresh: bool, resume: Path | None) -> None:
    """Print paused, already-complete, or completed training summary to stdout."""
    if result.interrupted:
        if result.epochs_completed > 0 and result.last_checkpoint.is_file():
            hint = _format_continue_hint(
                next_epoch=result.epochs_completed + 1,
                last_checkpoint=result.last_checkpoint,
                fresh=fresh,
                resume=resume,
            )
            console.print(
                f"\n[yellow]Training paused after Epoch {result.epochs_completed}/{result.target_epochs}[/yellow] "
                f"(saved to [cyan]{result.last_checkpoint}[/cyan]). {hint}"
            )
        else:
            console.print(
                f"\n[yellow]Training stopped during Epoch 1/{result.target_epochs}[/yellow] "
                "before any epoch finished (no checkpoint saved yet)."
            )
        raise typer.Exit(code=130)

    if result.already_complete:
        console.print(
            f"[green]Training already complete[/green] at Epoch "
            f"{result.epochs_completed}/{result.target_epochs} "
            f"([cyan]{result.last_checkpoint}[/cyan]). "
            "Pass [bold]--fresh[/bold] to restart from Epoch 1 or "
            "[bold]--epochs <N>[/bold] to train further."
        )
        return

    table = Table(title="Training Complete")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Output Dir", str(result.output_dir))
    if result.resumed_from is not None:
        table.add_row("Resumed From", str(result.resumed_from))
    table.add_row("Epochs Completed", str(result.epochs_completed))
    table.add_row("Global Step", str(result.global_step))
    table.add_row("Best Val PSNR", f"{result.best_psnr:.4f} dB")
    table.add_row("Best Val LPIPS", f"{result.best_lpips:.4f}")
    table.add_row("Last Checkpoint", str(result.last_checkpoint))
    table.add_row("Best PSNR Checkpoint", str(result.best_psnr_checkpoint))
    console.print(table)


@app.command()
def train(
    config: Annotated[Path, typer.Argument(help="Path to YAML experiment config.")],
    resume: Annotated[
        Path | None,
        typer.Option(
            help="Override auto-resume with an explicit checkpoint path "
            "(by default, <output_dir>/last.pt is resumed automatically)."
        ),
    ] = None,
    init_from: Annotated[
        Path | None,
        typer.Option(
            help="Warm-start model weights only from a pretrained checkpoint for fine-tuning "
            "(fresh optimizer/LR schedule starting at Epoch 1)."
        ),
    ] = None,
    fresh: Annotated[
        bool,
        typer.Option(
            "--fresh",
            help="Discard existing checkpoints/logs in output_dir and start from Epoch 1.",
        ),
    ] = False,
    epochs: Annotated[int | None, typer.Option(min=1, help="Override `train.epochs`.")] = None,
    batch_size: Annotated[
        int | None, typer.Option(min=1, help="Override `train.batch_size`.")
    ] = None,
    output_dir: Annotated[Path | None, typer.Option(help="Override `train.output_dir`.")] = None,
    manifest: Annotated[Path | None, typer.Option(help="Override `data.manifest_path`.")] = None,
    patch_size: Annotated[
        int | None, typer.Option(min=64, help="Override `data.patch_size`.")
    ] = None,
    override: Annotated[
        list[str] | None,
        typer.Option(
            "--override",
            help="Repeatable dotted YAML override (e.g. --override train.lr=1e-4).",
        ),
    ] = None,
    no_lpips: Annotated[
        bool, typer.Option("--no-lpips", help="Skip LPIPS during validation.")
    ] = False,
    progress: Annotated[
        bool | None,
        typer.Option(
            "--progress/--no-progress",
            help="Show live Rich training progress bars (auto-detected on TTY by default).",
        ),
    ] = None,
) -> None:
    """Train FLAVR, IFNet, or EMA-VFI from a YAML config; auto-resumes from `last.pt`."""
    from dfg.engine import train_from_config

    _require_file(config, "Config")
    if fresh and resume is not None:
        raise typer.BadParameter("Cannot use --fresh and --resume together.")
    if init_from is not None and resume is not None:
        raise typer.BadParameter("Cannot use --init-from and --resume together.")
    if resume is not None:
        _require_file(resume, "Resume checkpoint")
    if init_from is not None:
        _require_file(init_from, "Init checkpoint")
    if manifest is not None:
        _require_file(manifest, "Manifest")

    overrides = _parse_overrides(
        override,
        epochs=epochs,
        batch_size=batch_size,
        output_dir=output_dir,
        manifest=manifest,
        patch_size=patch_size,
    )
    with _guarded_cli():
        _clamp_warmup_epochs(config, overrides, epochs_flag=epochs)
        result = train_from_config(
            config_path=config,
            overrides=overrides or None,
            resume_from=resume,
            init_from=init_from,
            eval_lpips=not no_lpips,
            show_progress=progress,
            fresh=fresh,
        )

    _render_train_result(result, fresh=fresh, resume=resume)


@app.command("eval")
def evaluate(
    checkpoint: Annotated[Path, typer.Argument(help="Trained checkpoint (.pt) path.")],
    manifest: Annotated[
        Path | None, typer.Option(help="Optional dataset manifest override.")
    ] = None,
    split: Annotated[
        str, typer.Option(help="Manifest split to evaluate (`train`, `val`, `test`).")
    ] = "test",
    temporal_stride: Annotated[
        int | None,
        typer.Option(help="Optional evaluation temporal stride override (multiple of 4)."),
    ] = None,
    batch_size: Annotated[
        int | None, typer.Option(min=1, help="Evaluation batch size override.")
    ] = None,
    max_batches: Annotated[
        int | None, typer.Option(min=1, help="Cap number of evaluation batches.")
    ] = None,
    samples_per_clip: Annotated[
        int | None,
        typer.Option(min=1, help="Evenly sample N windows per clip across all clips in the split."),
    ] = None,
    patch_size: Annotated[
        int | None, typer.Option(min=64, help="Crop patch size (`None` = full frame).")
    ] = None,
    lpips_net: Annotated[str, typer.Option(help="LPIPS backbone (`vgg` or `alex`).")] = "vgg",
    profile_hw: Annotated[
        tuple[int, int],
        typer.Option(help="Spatial H W used to benchmark latency, GMACs, and VRAM."),
    ] = (256, 256),
    out_json: Annotated[Path | None, typer.Option(help="Optional output JSON report path.")] = None,
) -> None:
    """Evaluate one trained checkpoint on PSNR, SSIM, LPIPS, temporal flicker, and profiling."""
    from dfg.eval import evaluate_checkpoint

    _require_checkpoint_spec(checkpoint, "Checkpoint")
    if manifest is not None:
        _require_file(manifest, "Manifest")
    backbone = _validate_eval_options(lpips_net, profile_hw, split)
    _validate_eval_temporal_stride(temporal_stride)
    clean_split = split.strip().lower()

    with _guarded_cli():
        metrics = evaluate_checkpoint(
            checkpoint,
            manifest_path=manifest,
            split=clean_split,
            temporal_stride=temporal_stride,
            batch_size=batch_size,
            max_batches=max_batches,
            samples_per_clip=samples_per_clip,
            patch_size=patch_size,
            lpips_net=backbone,
            profile_hw=profile_hw,
        )
        _print_eval_table(f"Evaluation ({clean_split})", [metrics])

        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")
            console.print(f"[green]Saved metrics JSON:[/green] {out_json}")


def _render_compare_videos(
    *,
    ckpt_paths: list[Path],
    metrics_list: list[Any],
    sample_video: Path,
    gt_video: Path | None,
    out_dir: Path,
    tile_size: int | str | None,
    scene_threshold: float | None,
) -> None:
    """Render synchronized multi-model slow-mo grid, IFNet optical flow MP4, and error heatmap."""
    from dfg.engine import VideoSlowMoInferencer, load_model_from_checkpoint, release_model
    from dfg.engine.inferencer import resolve_amp_dtype, resolve_device
    from dfg.eval import (
        render_comparison_grid_video,
        render_error_heatmap_video,
        render_flow_video,
    )
    from dfg.video import probe_video

    device = resolve_device(None)
    amp_dtype = resolve_amp_dtype("bf16", device)
    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)

    ranked = sorted(
        zip(ckpt_paths, metrics_list, strict=True),
        key=lambda pair: float(pair[1].psnr),
        reverse=True,
    )
    if len(ranked) > 6:
        console.print(
            "[yellow]Notice:[/yellow] Comparison grid renders up to 6 panels; selecting top 6 by PSNR."
        )
        ranked = ranked[:6]

    panel_videos: dict[str, Path] = {}
    seen_labels: dict[str, int] = {}
    flow_done = False

    flow_target_idx = next(
        (idx for idx, (_, m) in enumerate(ranked) if m.arch == "ifnet"),
        next((idx for idx, (_, m) in enumerate(ranked) if m.arch == "emavfi"), None),
    )

    best_pred_video: Path | None = None
    best_pred_frames: int | None = None
    for idx, (ckpt_path, m) in enumerate(ranked):
        base_label = f"{m.arch}_k{m.context_frames}"
        count = seen_labels.get(base_label, 0) + 1
        seen_labels[base_label] = count
        label = base_label if count == 1 else f"{base_label}_{count}"

        model = None
        try:
            model, _ = load_model_from_checkpoint(ckpt_path, device=device)
            inferencer = VideoSlowMoInferencer(
                model,
                device=device,
                amp_dtype=amp_dtype,
                tile_size=tile_size,
                scene_threshold=scene_threshold,
            )
            pred_path = videos_dir / f"{label}_4x.mp4"
            res = inferencer.interpolate_video(sample_video, pred_path)
            panel_videos[label] = pred_path
            if best_pred_video is None:
                best_pred_video = pred_path
                best_pred_frames = res.output_frames

            if not flow_done and flow_target_idx == idx and getattr(model, "supports_flow", False):
                flow_out = out_dir / f"{m.arch}_flow.mp4"
                render_flow_video(
                    model,
                    sample_video,
                    flow_out,
                    device=device,
                    amp_dtype=amp_dtype,
                    sync_4x=True,
                    tile_size=tile_size,
                    scene_threshold=scene_threshold,
                )
                flow_done = True
                console.print(f"[green]Rendered optical flow MP4:[/green] {flow_out}")
        finally:
            release_model(model)

    if panel_videos:
        grid_path = render_comparison_grid_video(panel_videos, out_dir / "compare_grid.mp4")
        console.print(f"[green]Rendered comparison grid MP4:[/green] {grid_path}")

    if gt_video is not None and best_pred_video is not None:
        gt_meta = probe_video(gt_video)
        if (
            best_pred_frames is not None
            and gt_meta.nb_frames is not None
            and gt_meta.nb_frames != best_pred_frames
        ):
            console.print(
                f"[yellow]Warning:[/yellow] `--gt-video` frame count ({gt_meta.nb_frames}) differs from "
                f"4x prediction frame count ({best_pred_frames}); error heatmap will stop at shorter length."
            )
        heatmap_path = render_error_heatmap_video(
            best_pred_video, gt_video, out_dir / "error_heatmap.mp4"
        )
        console.print(f"[green]Rendered error heatmap MP4:[/green] {heatmap_path}")


@app.command()
def compare(
    checkpoints: Annotated[
        list[Path] | None, typer.Argument(help="Explicit checkpoint paths to benchmark.")
    ] = None,
    runs_dir: Annotated[
        Path | None,
        typer.Option(help="Directory of trained run folders (used when checkpoints omitted)."),
    ] = None,
    manifest: Annotated[
        Path | None, typer.Option(help="Optional dataset manifest override.")
    ] = None,
    split: Annotated[
        str, typer.Option(help="Manifest split to evaluate (`train`, `val`, `test`).")
    ] = "test",
    temporal_stride: Annotated[
        int | None,
        typer.Option(help="Optional evaluation temporal stride override (multiple of 4)."),
    ] = None,
    batch_size: Annotated[
        int | None, typer.Option(min=1, help="Evaluation batch size override.")
    ] = None,
    max_batches: Annotated[
        int | None, typer.Option(min=1, help="Cap number of evaluation batches.")
    ] = None,
    samples_per_clip: Annotated[
        int | None,
        typer.Option(min=1, help="Evenly sample N windows per clip across all clips in the split."),
    ] = None,
    patch_size: Annotated[
        int | None, typer.Option(min=64, help="Optional spatial evaluation crop.")
    ] = None,
    lpips_net: Annotated[str, typer.Option(help="LPIPS backbone (`vgg` or `alex`).")] = "vgg",
    profile_hw: Annotated[
        tuple[int, int],
        typer.Option(help="Spatial H W for latency, GMACs, and VRAM profiling."),
    ] = (256, 256),
    out_dir: Annotated[
        Path,
        typer.Option(help="Output directory for CSV, Markdown, Pareto PNG, and MP4s."),
    ] = Path("results/compare"),
    sample_video: Annotated[
        Path | None,
        typer.Option(help="Optional high-FPS clip to render comparison grid & optical flow MP4s."),
    ] = None,
    gt_video: Annotated[
        Path | None,
        typer.Option(
            help="Optional ground-truth 4x video paired with `--sample-video` for error heatmap MP4."
        ),
    ] = None,
    tile_size: Annotated[
        str, typer.Option(help="Tiling mode when `--sample-video` is set.")
    ] = "auto",
    scene_threshold: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Scene-cut threshold.")
    ] = 0.35,
    no_scene_cut: Annotated[
        bool, typer.Option(help="Disable scene-cut detection on `--sample-video`.")
    ] = False,
) -> None:
    """Benchmark multiple checkpoints and emit CSV, Markdown, quality-vs-latency chart, and MP4s."""
    from dfg.engine import discover_run_checkpoints, parse_tile_size
    from dfg.eval import evaluate_checkpoint, write_benchmark_reports

    if checkpoints and runs_dir is not None:
        raise typer.BadParameter(
            "Provide either explicit checkpoint paths or `--runs-dir`, not both."
        )
    if gt_video is not None and sample_video is None:
        raise typer.BadParameter("`--gt-video` requires `--sample-video`.")

    backbone = _validate_eval_options(lpips_net, profile_hw, split)
    _validate_eval_temporal_stride(temporal_stride)
    clean_split = split.strip().lower()

    try:
        parsed_tile = parse_tile_size(tile_size)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    with _guarded_cli():
        if checkpoints:
            ckpt_paths = [_require_checkpoint_spec(p, "Checkpoint") for p in checkpoints]
        else:
            ckpt_paths = discover_run_checkpoints(runs_dir or Path("runs"))

        if manifest is not None:
            _require_file(manifest, "Manifest")
        if sample_video is not None:
            _require_file(sample_video, "Sample video")
        if gt_video is not None:
            _require_file(gt_video, "Ground-truth video")

        metrics_list = [
            evaluate_checkpoint(
                ckpt,
                manifest_path=manifest,
                split=clean_split,
                temporal_stride=temporal_stride,
                batch_size=batch_size,
                max_batches=max_batches,
                samples_per_clip=samples_per_clip,
                patch_size=patch_size,
                lpips_net=backbone,
                profile_hw=profile_hw,
            )
            for ckpt in ckpt_paths
        ]

        _print_eval_table(f"Architecture Benchmark ({clean_split})", metrics_list)
        csv_path, md_path, png_path = write_benchmark_reports(metrics_list, out_dir)
        console.print(f"[green]CSV report:[/green] {csv_path}")
        console.print(f"[green]Markdown report:[/green] {md_path}")
        console.print(f"[green]Pareto chart:[/green] {png_path}")

        if sample_video is not None:
            _render_compare_videos(
                ckpt_paths=ckpt_paths,
                metrics_list=metrics_list,
                sample_video=sample_video,
                gt_video=gt_video,
                out_dir=out_dir,
                tile_size=parsed_tile,
                scene_threshold=None if no_scene_cut else scene_threshold,
            )


@app.command()
def slowmo(
    input_video: Annotated[Path, typer.Argument(help="Input video file (.mp4/.mov/.mkv).")],
    output_video: Annotated[Path, typer.Argument(help="Output 4x slow-motion MP4 path.")],
    checkpoint: Annotated[Path | None, typer.Option(help="Optional checkpoint `.pt` path.")] = None,
    arch: Annotated[
        str, typer.Option(help="Architecture fallback when `--checkpoint` omitted.")
    ] = "ifnet",
    context: Annotated[
        int, typer.Option(help="Temporal context window K (`2` or `4`) fallback.")
    ] = 4,
    tile_size: Annotated[
        str, typer.Option(help="Spatial tiling ('auto', 'off', or int >= 64).")
    ] = "auto",
    tile_overlap: Annotated[
        int, typer.Option(min=0, help="Raised-cosine tile overlap in pixels.")
    ] = 64,
    scene_threshold: Annotated[
        float, typer.Option(min=0.0, max=1.0, help="Scene-cut reset threshold.")
    ] = 0.35,
    no_scene_cut: Annotated[
        bool, typer.Option(help="Disable hard-cut frame duplication fallback.")
    ] = False,
    fps: Annotated[
        float | None, typer.Option(min=1.0, help="Output FPS override (default=input FPS).")
    ] = None,
    crf: Annotated[
        int, typer.Option(min=0, max=51, help="FFmpeg H.264/H.265 CRF quality factor.")
    ] = 18,
    codec: Annotated[str, typer.Option(help="FFmpeg output video codec.")] = "libx264",
    slow_audio: Annotated[
        bool, typer.Option(help="Time-stretch input audio to 0.25x speed.")
    ] = False,
    flow_out: Annotated[
        Path | None, typer.Option(help="Optional output MP4 path for IFNet HSV optical flow.")
    ] = None,
    static_gate: Annotated[
        bool,
        typer.Option(
            "--static-gate/--no-static-gate",
            help="Suppress flow bleed & keycap deformation on stationary background pixels.",
        ),
    ] = True,
) -> None:
    """Convert any input video clip into 4x slow-motion MP4 using FLAVR, IFNet, or EMA-VFI."""
    from dfg.engine import (
        VideoSlowMoInferencer,
        load_model_from_checkpoint,
        parse_tile_size,
        release_model,
    )
    from dfg.engine.inferencer import resolve_amp_dtype, resolve_device
    from dfg.eval import render_flow_video
    from dfg.models import build_model

    _require_file(input_video, "Input video")
    if checkpoint is not None:
        _require_checkpoint_spec(checkpoint, "Checkpoint")
    else:
        if arch == "film":
            checkpoint = Path("film")
        elif arch not in SUPPORTED_ARCHS:
            raise typer.BadParameter(
                f"--arch must be one of {(*SUPPORTED_ARCHS, 'film')}; got {arch!r}."
            )
        elif context not in VALID_CONTEXT_FRAMES:
            raise typer.BadParameter(
                f"--context must be one of {VALID_CONTEXT_FRAMES}; got {context}."
            )

    try:
        parsed_tile = parse_tile_size(tile_size)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    device = resolve_device(None)
    amp_dtype = resolve_amp_dtype("bf16", device)
    effective_cut = None if no_scene_cut else scene_threshold
    model = None
    with _guarded_cli():
        try:
            if checkpoint is not None:
                model, cfg = load_model_from_checkpoint(checkpoint, device=device)
                model_arch = getattr(model, "arch", cfg.model.arch)
                weight_note = (
                    f"checkpoint ({checkpoint}) [{model_arch} K={cfg.model.context_frames}]"
                )
            else:
                console.print(
                    f"[yellow]Notice:[/yellow] No --checkpoint provided; "
                    f"using untrained {arch} (K={context})."
                )
                model = build_model(arch=arch, context_frames=context).to(device).eval()
                weight_note = f"untrained ({arch} K={context})"

            if flow_out is not None and not getattr(model, "supports_flow", False):
                raise typer.BadParameter(
                    f"--flow-out is only supported for flow-exposing models (IFNet, EMAVFINet); "
                    f"got {type(model).__name__}."
                )

            inferencer = VideoSlowMoInferencer(
                model,
                device=device,
                amp_dtype=amp_dtype,
                tile_size=parsed_tile,
                tile_overlap=tile_overlap,
                scene_threshold=effective_cut,
                static_gate=static_gate,
            )
            res = inferencer.interpolate_video(
                input_video,
                output_video,
                output_fps=fps,
                crf=crf,
                codec=codec,
                slow_audio=slow_audio,
            )

            if flow_out is not None:
                render_flow_video(
                    model,
                    input_video,
                    flow_out,
                    device=device,
                    amp_dtype=amp_dtype,
                    sync_4x=True,
                    crf=crf,
                    codec=codec,
                    output_fps=fps,
                    tile_size=parsed_tile,
                    tile_overlap=tile_overlap,
                    scene_threshold=effective_cut,
                )
        finally:
            release_model(model)

    console.print(
        f"[bold green]4x slow-mo complete:[/bold green] {res.output_path} | "
        f"{res.input_frames} -> {res.output_frames} frames @ {res.output_fps:.2f} fps | "
        f"cuts={res.scene_cuts} | tiles/int={res.tiles_per_interval} | "
        f"time={res.elapsed_sec:.2f}s | vram={res.peak_vram_mb:.1f} MB | {weight_note}"
    )
    if flow_out is not None:
        console.print(f"[green]Optical flow MP4:[/green] {flow_out}")


@app.command()
def demo(
    checkpoint: Annotated[
        Path | None, typer.Option(help="Optional default checkpoint for the UI.")
    ] = None,
    host: Annotated[str, typer.Option(help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535, help="Server TCP port.")] = 7860,
    share: Annotated[bool, typer.Option(help="Enable Gradio public share tunnel.")] = False,
    workspace_dir: Annotated[
        Path | None, typer.Option(help="Optional session artifact directory.")
    ] = None,
) -> None:
    """Launch the interactive Gradio 6 studio for 4x slow-mo and 3-architecture comparison."""
    from dfg.app import launch_demo

    if checkpoint is not None:
        _require_checkpoint_spec(checkpoint, "Checkpoint")
    console.print(f"[bold cyan]Starting dfg Gradio studio[/bold cyan] on http://{host}:{port}")
    with _guarded_cli():
        launch_demo(
            default_checkpoint=checkpoint,
            server_name=host,
            server_port=port,
            share=share,
            workspace_dir=workspace_dir,
        )
