from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from vo_gnss_guard.benchmark.experiments import run_all_benchmarks
from vo_gnss_guard.calibration.calibrator import calibrate_from_chessboard
from vo_gnss_guard.config import PipelineConfig
from vo_gnss_guard.pipeline import VisualOdometryPipeline

app = typer.Typer(
    name="vo-guard",
    help="GNSS-Denied Visual Odometry & Quality-Aware Motion Estimator CLI.",
    no_args_is_help=True,
)
console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


@app.command()
def run(
    video: Annotated[Path, typer.Option(..., exists=True, help="Шлях до вхідного відеофайлу.")],
    config: Annotated[Path | None, typer.Option(help="Шлях до YAML-конфігурації.")] = None,
    calibration: Annotated[Path | None, typer.Option(help="Перевизначити файл калібрування K/dist.")] = None,
    output_dir: Annotated[Path | None, typer.Option(help="Каталог для відео, CSV і JSON.")] = None,
    max_frames: Annotated[int | None, typer.Option(help="Обмежити кількість кадрів.")] = None,
    closed_loop: Annotated[bool, typer.Option(help="Рахувати closure drift (повернення в точку старту).")] = False,
    no_video: Annotated[bool, typer.Option(help="Вимкнути запис HUD-відео для чистого профілювання.")] = False,
    show: Annotated[bool, typer.Option("--show", help="Увімкнути інтерактивне live-вікно HUD (q/ESC, SPACE, s/p, r).")] = False,
    max_display_width: Annotated[int | None, typer.Option(help="Максимальна ширина live-вікна (px).")] = None,
    max_display_height: Annotated[int | None, typer.Option(help="Максимальна висота live-вікна (px).")] = None,
    snapshot_interval: Annotated[int | None, typer.Option(help="Автозбереження HUD-кадру кожні N кадрів.")] = None,
    snapshot_on_events: Annotated[bool, typer.Option("--snapshot-on-events", help="Автозбереження HUD при критичних подіях (DEGRADED_BLUR/RANSAC_FAILED/LOW_FEATURES).")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Запуск пайплайну візуальної одометрії на відео."""
    _setup_logging(verbose)
    cfg = PipelineConfig.from_yaml(config) if config else PipelineConfig()

    if calibration is not None:
        cfg.calibration.calibration_file = calibration
    if output_dir is not None:
        cfg.output.output_dir = output_dir
    if show:
        cfg.output.show_live = True
    if max_display_width is not None:
        cfg.output.max_display_width = max_display_width
    if max_display_height is not None:
        cfg.output.max_display_height = max_display_height
    if snapshot_interval is not None:
        cfg.output.snapshot_interval = snapshot_interval
    if snapshot_on_events:
        cfg.output.snapshot_on_events = True

    needs_hud = (
        cfg.output.show_live
        or cfg.output.snapshot_interval is not None
        or cfg.output.snapshot_on_events
    )
    if no_video:
        cfg.output.save_video = False
        if not needs_hud:
            cfg.output.render_hud = False
    if needs_hud:
        cfg.output.render_hud = True

    pipeline = VisualOdometryPipeline(cfg)
    summary = pipeline.run_video(
        video,
        max_frames=max_frames,
        closed_loop=closed_loop,
        show_live=cfg.output.show_live,
    )

    table = Table(title="VO-GNSS-Guard Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Frames (Valid / Total)", f"{summary.valid_motion_frames} / {summary.total_frames}")
    table.add_row("Degraded Blur Frames", str(summary.degraded_blur_frames))
    table.add_row("Calibration Mode", summary.calibration_mode)
    table.add_row("Mean FPS", f"{summary.fps_mean:.2f}")
    table.add_row("Total Latency (mean / p95)", f"{summary.latency_stats_ms['total']['mean']} / {summary.latency_stats_ms['total']['p95']} ms")
    table.add_row("Mean Inlier Ratio", f"{summary.mean_inlier_ratio * 100:.1f}%")
    table.add_row("CLAHE Activation Rate", f"{summary.clahe_activation_rate * 100:.1f}%")
    table.add_row("Final Pose (X, Y, Yaw)", f"({summary.final_pose_x_m:.2f}m, {summary.final_pose_y_m:.2f}m, {summary.final_yaw_deg:.1f}°)")
    table.add_row("Total Distance", f"{summary.total_distance_m:.2f} m")
    if summary.closure_drift_m is not None:
        table.add_row("Closure Drift", f"{summary.closure_drift_m:.3f} m ({summary.closure_drift_pct:.2f}%)")
    saved_snaps = len(pipeline.snapshot_exporter.saved_paths)
    if saved_snaps > 0:
        table.add_row("Saved Snapshots", f"{saved_snaps} ({pipeline.snapshot_exporter.snapshots_dir})")

    console.print(table)


@app.command()
def calibrate(
    images_dir: Annotated[Path, typer.Option(..., exists=True, file_okay=False, help="Папка з фото шахівниці.")],
    output: Annotated[Path, typer.Option(help="Вихідний файл калібрування (.yaml або .json).")] = Path("configs/camera_calib.yaml"),
    cols: Annotated[int, typer.Option(help="Внутрішні кути по горизонталі.")] = 9,
    rows: Annotated[int, typer.Option(help="Внутрішні кути по вертикалі.")] = 6,
    square_size_m: Annotated[float, typer.Option(help="Розмір клітинки у метрах.")] = 0.025,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Калібрування камери за серією зображень шахівниці."""
    _setup_logging(verbose)
    calib = calibrate_from_chessboard(images_dir, pattern_size=(cols, rows), square_size_m=square_size_m)
    calib.save(output)
    console.print(f"[green]Calibration saved to {output}[/green] (reproj_error={calib.reprojection_error:.4f} px)")


@app.command()
def benchmark(
    output: Annotated[Path, typer.Option(help="JSON-файл для збереження результатів експериментів.")] = Path("outputs/benchmarks.json"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Запуск 3 інженерних експериментів (remap vs undistort, CLAHE+RANSAC, drift/latency)."""
    _setup_logging(verbose)
    console.print("[bold cyan]Running engineering benchmarks...[/bold cyan]")
    results = run_all_benchmarks(output_path=output)
    console.print_json(json.dumps(results, indent=2))
    console.print(f"[green]Saved benchmark report to {output}[/green]")


if __name__ == "__main__":
    app()