"""Remove video background and export a transparent sprite sheet."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import click
import cv2
import numpy as np
from PIL import Image
from rembg import new_session, remove
from tqdm import tqdm

DEFAULT_MODEL = "birefnet-general"
FRAME_COUNT = 16
GRID_COLS = 4
GRID_ROWS = 4
HQ_MIN_EDGE = 1024  # rembg BiRefNet internal size — upscale smaller frames to this
HQ_TILE_SIZE = 1024
HQ_TILE_OVERLAP = 128
DEFAULT_OUTPUT_SCALE = 2.0
CLEAN_ALPHA_THRESHOLD = 45
CLEAN_ATTACH_DILATE = 7


@dataclass
class VideoInfo:
    path: Path
    fps: float
    total_frames: int
    duration: float
    width: int
    height: int


def get_video_info(video_path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if total_frames < 1:
        raise ValueError("Video has no readable frames.")

    duration = total_frames / fps if fps > 0 else 0.0
    return VideoInfo(video_path, fps, total_frames, duration, width, height)


def _read_frame_at_index(cap: cv2.VideoCapture, frame_index: int) -> Image.Image | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index))
    ok, bgr = cap.read()
    if not ok:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _read_frame_at_time(cap: cv2.VideoCapture, time_sec: float, fps: float) -> Image.Image | None:
    frame_index = int(round(max(0.0, time_sec) * fps))
    return _read_frame_at_index(cap, frame_index)


def preview_frame(video_path: Path, time_sec: float) -> Image.Image | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame = _read_frame_at_time(cap, time_sec, fps)
    cap.release()
    return frame


def extract_frames_range(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    frame_count: int,
) -> list[Image.Image]:
    info = get_video_info(video_path)
    start_sec = max(0.0, min(float(start_sec), info.duration))
    end_sec = max(start_sec, min(float(end_sec), info.duration))
    if end_sec <= start_sec:
        end_sec = min(start_sec + 0.05, info.duration)

    if frame_count < 1:
        raise ValueError("frame_count must be at least 1")

    if frame_count == 1:
        times = [(start_sec + end_sec) / 2]
    else:
        span = end_sec - start_sec
        times = [start_sec + (i * span / (frame_count - 1)) for i in range(frame_count)]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[Image.Image] = []
    for time_sec in times:
        frame = _read_frame_at_time(cap, time_sec, fps)
        if frame is not None:
            frames.append(frame)

    cap.release()
    if not frames:
        raise ValueError("Failed to read frames from the selected range.")
    return frames


def extract_frames(video_path: Path, frame_count: int) -> list[Image.Image]:
    info = get_video_info(video_path)
    return extract_frames_range(video_path, 0.0, info.duration, frame_count)


def sprite_grid_size(frame_count: int) -> tuple[int, int]:
    cols = max(1, math.ceil(math.sqrt(frame_count)))
    rows = max(1, math.ceil(frame_count / cols))
    return cols, rows


def frames_to_gif(frames: list[Image.Image], clip_duration_sec: float) -> Path:
    if not frames:
        raise ValueError("No frames to export as GIF.")

    if clip_duration_sec <= 0:
        duration_ms = 100
    else:
        duration_ms = max(20, int((clip_duration_sec * 1000) / len(frames)))

    rgba_frames = [frame.convert("RGBA") for frame in frames]
    tmp = tempfile.NamedTemporaryFile(suffix=".gif", delete=False)
    tmp.close()
    out_path = Path(tmp.name)

    rgba_frames[0].save(
        out_path,
        save_all=True,
        append_images=rgba_frames[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
        format="GIF",
        transparency=0,
    )
    return out_path


def upscale_image(image: Image.Image, scale: float) -> Image.Image:
    if scale <= 1.0:
        return image
    new_w = max(1, int(round(image.width * scale)))
    new_h = max(1, int(round(image.height * scale)))
    return image.resize((new_w, new_h), Image.Resampling.LANCZOS)


def ensure_min_edge(image: Image.Image, min_edge: int = HQ_MIN_EDGE) -> Image.Image:
    longest = max(image.width, image.height)
    if longest >= min_edge:
        return image
    return upscale_image(image, min_edge / longest)


def _labels_attached_to_main(
    labels: np.ndarray, num_labels: int, main_label: int, bridge: int = CLEAN_ATTACH_DILATE
) -> set[int]:
    """Grow from the main subject to only physically nearby parts (wings, limbs)."""
    kept = {main_label}
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge, bridge))
    changed = True
    while changed:
        changed = False
        union = np.zeros(labels.shape, dtype=np.uint8)
        for label in kept:
            union[labels == label] = 255
        union_dilated = cv2.dilate(union, bridge_kernel, iterations=1)
        for label in range(1, num_labels):
            if label in kept:
                continue
            component = (labels == label).astype(np.uint8) * 255
            if cv2.countNonZero(cv2.bitwise_and(component, union_dilated)) > 0:
                kept.add(label)
                changed = True
    return kept


def _clean_alpha_channel(alpha: np.ndarray) -> np.ndarray:
    """Remove detached background chunks, speckles, and gray fringe from alpha."""
    threshold = CLEAN_ALPHA_THRESHOLD
    binary = (alpha >= threshold).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return np.where(alpha >= threshold, alpha, 0).astype(np.uint8)

    areas = stats[1:, cv2.CC_STAT_AREA]
    main_label = 1 + int(np.argmax(areas))
    kept_labels = _labels_attached_to_main(labels, num_labels, main_label)

    keep = np.zeros_like(binary)
    for label in kept_labels:
        keep[labels == label] = 255

    cleaned = np.where(keep > 0, alpha, 0).astype(np.uint8)

    fringe_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    cleaned = cv2.erode(cleaned, fringe_kernel, iterations=1)

    return np.where(cleaned >= threshold, cleaned, 0).astype(np.uint8)


def clean_cutout(image: Image.Image) -> Image.Image:
    """Strip leftover background patches and defringe semi-transparent pixels."""
    rgba = np.array(image.convert("RGBA"))
    alpha = _clean_alpha_channel(rgba[:, :, 3])
    rgba[:, :, 3] = alpha
    rgba[alpha < CLEAN_ALPHA_THRESHOLD, :3] = 0
    return Image.fromarray(rgba)


def _apply_mask_to_image(frame: Image.Image, mask: Image.Image) -> Image.Image:
    rgba = frame.convert("RGBA")
    rgba.putalpha(mask.convert("L"))
    return clean_cutout(rgba)


def _remove_single(
    frame: Image.Image,
    session,
    alpha_matting: bool,
    fg_threshold: int,
    bg_threshold: int,
    erode_size: int,
) -> Image.Image:
    rgba = frame.convert("RGBA")

    if alpha_matting:
        result = remove(
            rgba,
            session=session,
            alpha_matting=True,
            alpha_matting_foreground_threshold=fg_threshold,
            alpha_matting_background_threshold=bg_threshold,
            alpha_matting_erode_size=erode_size,
            post_process_mask=True,
        )
        return clean_cutout(result)

    mask = remove(
        rgba,
        session=session,
        only_mask=True,
        post_process_mask=True,
    )
    return _apply_mask_to_image(rgba, mask)


def _remove_tiled(
    frame: Image.Image,
    session,
    alpha_matting: bool,
    fg_threshold: int,
    bg_threshold: int,
    erode_size: int,
    tile_size: int = HQ_TILE_SIZE,
    overlap: int = HQ_TILE_OVERLAP,
) -> Image.Image:
    """Process large frames in overlapping tiles to avoid rembg 1024px downscale."""
    source = frame.convert("RGBA")
    w, h = source.size
    result_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    result_alpha = np.zeros((h, w), dtype=np.uint8)
    step = max(1, tile_size - overlap)

    for top in range(0, h, step):
        for left in range(0, w, step):
            right = min(left + tile_size, w)
            bottom = min(top + tile_size, h)
            tile = source.crop((left, top, right, bottom))

            if tile.width < tile_size or tile.height < tile_size:
                padded = Image.new("RGBA", (tile_size, tile_size), (0, 0, 0, 0))
                padded.paste(tile, (0, 0), tile)
                work = padded
                crop_box = (0, 0, tile.width, tile.height)
            else:
                work = tile
                crop_box = (0, 0, tile.width, tile.height)

            processed = _remove_single(
                work,
                session,
                alpha_matting,
                fg_threshold,
                bg_threshold,
                erode_size,
            ).crop(crop_box)

            tile_arr = np.array(processed)
            tile_h, tile_w = tile_arr.shape[:2]
            tile_alpha = tile_arr[:, :, 3]
            region_alpha = result_alpha[top:bottom, left:right]
            replace = tile_alpha > region_alpha
            region_alpha[replace] = tile_alpha[replace]
            result_alpha[top:bottom, left:right] = region_alpha
            region_rgb = result_rgb[top:bottom, left:right]
            region_rgb[replace] = tile_arr[:, :, :3][replace]
            result_rgb[top:bottom, left:right] = region_rgb

    merged = np.dstack([result_rgb, result_alpha])
    return clean_cutout(Image.fromarray(merged))


def remove_frame_background(
    frame: Image.Image,
    session,
    alpha_matting: bool,
    fg_threshold: int,
    bg_threshold: int,
    erode_size: int,
) -> Image.Image:
    w, h = frame.size
    needs_tiles = w > HQ_TILE_SIZE or h > HQ_TILE_SIZE

    if needs_tiles:
        return _remove_tiled(
            frame,
            session,
            alpha_matting,
            fg_threshold,
            bg_threshold,
            erode_size,
        )

    prepared = ensure_min_edge(frame, HQ_MIN_EDGE)
    return _remove_single(
        prepared,
        session,
        alpha_matting,
        fg_threshold,
        bg_threshold,
        erode_size,
    )


def apply_output_scale(frames: list[Image.Image], scale: float) -> list[Image.Image]:
    if scale <= 1.0:
        return frames
    return [upscale_image(frame, scale) for frame in frames]


def save_png_hq(image: Image.Image, path: str | Path) -> None:
    image.save(path, "PNG", compress_level=3)


def trim_to_content(image: Image.Image, padding: int) -> Image.Image:
    alpha = image.split()[3]
    bbox = alpha.getbbox()
    if bbox is None:
        return image

    left = max(0, bbox[0] - padding)
    top = max(0, bbox[1] - padding)
    right = min(image.width, bbox[2] + padding)
    bottom = min(image.height, bbox[3] + padding)
    return image.crop((left, top, right, bottom))


def normalize_frame_sizes(frames: list[Image.Image]) -> list[Image.Image]:
    max_w = max(frame.width for frame in frames)
    max_h = max(frame.height for frame in frames)

    normalized: list[Image.Image] = []
    for frame in frames:
        canvas = Image.new("RGBA", (max_w, max_h), (0, 0, 0, 0))
        offset_x = (max_w - frame.width) // 2
        offset_y = (max_h - frame.height) // 2
        canvas.paste(frame, (offset_x, offset_y), frame)
        normalized.append(canvas)

    return normalized


def build_sprite_sheet(
    frames: list[Image.Image],
    cols: int,
    rows: int,
    padding: int,
) -> tuple[Image.Image, dict]:
    if len(frames) > cols * rows:
        frames = frames[: cols * rows]
        click.echo(
            f"Warning: trimming to {cols * rows} frames for the sprite grid.",
            err=True,
        )

    trimmed = [trim_to_content(frame, padding) for frame in frames]
    normalized = normalize_frame_sizes(trimmed)

    cell_w = normalized[0].width
    cell_h = normalized[0].height
    sheet_w = cols * cell_w
    sheet_h = rows * cell_h
    sheet = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))

    frame_meta: list[dict] = []
    for index, frame in enumerate(normalized):
        row = index // cols
        col = index % cols
        x = col * cell_w
        y = row * cell_h
        sheet.paste(frame, (x, y), frame)
        frame_meta.append({"index": index, "x": x, "y": y, "width": cell_w, "height": cell_h})

    while len(frame_meta) < cols * rows:
        index = len(frame_meta)
        row = index // cols
        col = index % cols
        frame_meta.append(
            {
                "index": index,
                "x": col * cell_w,
                "y": row * cell_h,
                "width": cell_w,
                "height": cell_h,
                "empty": True,
            }
        )

    metadata = {
        "frameCount": len(frames),
        "columns": cols,
        "rows": rows,
        "frameWidth": cell_w,
        "frameHeight": cell_h,
        "sheetWidth": sheet_w,
        "sheetHeight": sheet_h,
        "frames": frame_meta[: len(frames)],
    }
    return sheet, metadata


def process_clip(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    frame_count: int,
    model: str,
    alpha_matting: bool,
    fg_threshold: int,
    bg_threshold: int,
    erode_size: int,
    trim_padding: int,
    cols: int | None = None,
    rows: int | None = None,
    output_scale: float = DEFAULT_OUTPUT_SCALE,
    progress_callback=None,
) -> tuple[Image.Image, dict, Path, list[Image.Image]]:
    """Process a trimmed clip into sprite sheet, metadata, GIF, and frames."""
    frames = extract_frames_range(video_path, start_sec, end_sec, frame_count)
    session = new_session(model)

    processed: list[Image.Image] = []
    for index, frame in enumerate(frames):
        processed.append(
            remove_frame_background(
                frame,
                session,
                alpha_matting,
                fg_threshold,
                bg_threshold,
                erode_size,
            )
        )
        if progress_callback:
            progress_callback(index + 1, len(frames))

    processed = apply_output_scale(processed, output_scale)

    if cols is None or rows is None:
        cols, rows = sprite_grid_size(frame_count)

    sheet, metadata = build_sprite_sheet(processed, cols, rows, trim_padding)
    metadata["clip"] = {
        "startSec": round(start_sec, 3),
        "endSec": round(end_sec, 3),
        "durationSec": round(max(0.0, end_sec - start_sec), 3),
    }
    metadata["quality"] = {
        "model": model,
        "alphaMatting": alpha_matting,
        "outputScale": output_scale,
        "hqMinEdge": HQ_MIN_EDGE,
    }

    gif_path = frames_to_gif(processed, max(0.0, end_sec - start_sec))
    return sheet, metadata, gif_path, processed


def process_video(
    input_path: Path,
    output_path: Path,
    frame_count: int,
    cols: int,
    rows: int,
    model: str,
    alpha_matting: bool,
    fg_threshold: int,
    bg_threshold: int,
    erode_size: int,
    trim_padding: int,
    save_frames: bool,
    metadata_path: Path | None,
    output_scale: float = DEFAULT_OUTPUT_SCALE,
) -> None:
    click.echo(f"Extracting {frame_count} frame(s) from {input_path.name}...")
    frames = extract_frames(input_path, frame_count)

    click.echo(f"Removing backgrounds with model '{model}'...")
    session = new_session(model)
    processed: list[Image.Image] = []
    for frame in tqdm(frames, desc="Processing frames", unit="frame"):
        processed.append(
            remove_frame_background(
                frame,
                session,
                alpha_matting,
                fg_threshold,
                bg_threshold,
                erode_size,
            )
        )

    processed = apply_output_scale(processed, output_scale)

    if save_frames:
        frames_dir = output_path.parent / f"{output_path.stem}_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(processed):
            frame.save(frames_dir / f"frame_{index:02d}.png")

    click.echo("Building sprite sheet...")
    sheet, metadata = build_sprite_sheet(processed, cols, rows, trim_padding)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_png_hq(sheet, output_path)
    click.echo(f"Saved sprite sheet: {output_path}")

    meta_dest = metadata_path or output_path.with_suffix(".json")
    meta_dest.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    click.echo(f"Saved metadata: {meta_dest}")


@click.command()
@click.argument("input", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    help="Output sprite sheet PNG. Defaults to <video>_spritesheet.png",
)
@click.option(
    "--frames",
    "frame_count",
    default=FRAME_COUNT,
    show_default=True,
    help="Number of frames to sample from the video.",
)
@click.option(
    "--cols",
    default=GRID_COLS,
    show_default=True,
    help="Sprite sheet columns.",
)
@click.option(
    "--rows",
    default=GRID_ROWS,
    show_default=True,
    help="Sprite sheet rows.",
)
@click.option(
    "-m",
    "--model",
    default=DEFAULT_MODEL,
    show_default=True,
    help="Background removal model (same as bgRemover).",
)
@click.option(
    "--alpha-matting/--no-alpha-matting",
    default=False,
    show_default=True,
    help="Alpha matting for soft edges. Off is better for star/particle backgrounds.",
)
@click.option("--fg-threshold", default=240, show_default=True)
@click.option("--bg-threshold", default=10, show_default=True)
@click.option("--erode-size", default=10, show_default=True)
@click.option(
    "--output-scale",
    default=DEFAULT_OUTPUT_SCALE,
    show_default=True,
    type=float,
    help="Upscale each frame after processing (2 = double resolution).",
)
@click.option(
    "--trim-padding",
    default=4,
    show_default=True,
    help="Padding around trimmed frame content in pixels.",
)
@click.option(
    "--save-frames",
    is_flag=True,
    help="Also save individual transparent PNG frames.",
)
@click.option(
    "--metadata",
    "metadata_path",
    type=click.Path(path_type=Path),
    help="Optional JSON metadata output path.",
)
def main(
    input: Path,
    output: Path | None,
    frame_count: int,
    cols: int,
    rows: int,
    model: str,
    alpha_matting: bool,
    fg_threshold: int,
    bg_threshold: int,
    erode_size: int,
    trim_padding: int,
    save_frames: bool,
    metadata_path: Path | None,
    output_scale: float,
) -> None:
    """Remove video background and export a transparent 16-frame sprite sheet.

  Frames are sampled evenly across the video, backgrounds are removed,
  then frames are packed into a grid (4x4 by default).
    """
    if frame_count < 1:
        click.echo("--frames must be at least 1.", err=True)
        sys.exit(1)

    if cols < 1 or rows < 1:
        click.echo("--cols and --rows must be at least 1.", err=True)
        sys.exit(1)

    if frame_count > cols * rows:
        click.echo(
            f"Warning: {frame_count} frames will not fit in a {cols}x{rows} grid "
            f"({cols * rows} cells). Extra frames will be dropped.",
            err=True,
        )

    output_path = output or input.with_name(f"{input.stem}_spritesheet.png")

    try:
        process_video(
            input,
            output_path,
            frame_count,
            cols,
            rows,
            model,
            alpha_matting,
            fg_threshold,
            bg_threshold,
            erode_size,
            trim_padding,
            save_frames,
            metadata_path,
            output_scale,
        )
    except click.ClickException as exc:
        click.echo(str(exc), err=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
