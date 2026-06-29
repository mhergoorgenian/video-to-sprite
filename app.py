"""Web UI: video background removal to sprite sheet."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import gradio as gr
from video_sprite import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_SCALE,
    FRAME_COUNT,
    GRID_COLS,
    GRID_ROWS,
    apply_output_scale,
    build_sprite_sheet,
    extract_frames,
    remove_frame_background,
    save_png_hq,
)
from rembg import new_session

_sessions: dict[str, object] = {}


def get_session(model: str):
    if model not in _sessions:
        _sessions[model] = new_session(model)
    return _sessions[model]


def video_to_sprite_sheet(
    video_path: str | None,
    frame_count: int,
    cols: int,
    rows: int,
    model: str,
    alpha_matting: bool,
    trim_padding: int,
    output_scale: float,
):
    if not video_path:
        return None, None

    input_path = Path(video_path)
    frames = extract_frames(input_path, int(frame_count))
    session = get_session(model)

    processed = [
        remove_frame_background(
            frame,
            session,
            alpha_matting,
            240,
            10,
            10,
        )
        for frame in frames
    ]

    processed = apply_output_scale(processed, float(output_scale))
    sheet, metadata = build_sprite_sheet(processed, int(cols), int(rows), int(trim_padding))

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        save_png_hq(sheet, tmp.name)
        sheet_path = tmp.name

    return sheet_path, json.dumps(metadata, indent=2)


with gr.Blocks(title="Video to Sprite Sheet", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Video to Sprite Sheet\n"
        "Remove the video background and export a **16-frame** transparent sprite sheet "
        "(4×4 grid by default)."
    )

    with gr.Row():
        with gr.Column():
            video_input = gr.Video(label="Input video")
            frame_count = gr.Slider(1, 64, value=FRAME_COUNT, step=1, label="Frame count")
            cols = gr.Slider(1, 8, value=GRID_COLS, step=1, label="Columns")
            rows = gr.Slider(1, 8, value=GRID_ROWS, step=1, label="Rows")
            model = gr.Dropdown(
                choices=[
                    ("BiRefNet General (best)", "birefnet-general"),
                    ("BiRefNet Portrait", "birefnet-portrait"),
                    ("BiRefNet Lite (faster)", "birefnet-general-lite"),
                    ("ISNet General", "isnet-general-use"),
                ],
                value=DEFAULT_MODEL,
                label="Model",
            )
            alpha_matting = gr.Checkbox(label="Alpha matting (recommended)", value=True)
            output_scale = gr.Slider(1, 4, value=DEFAULT_OUTPUT_SCALE, step=0.5, label="Output scale")
            trim_padding = gr.Slider(0, 32, value=4, step=1, label="Trim padding")
            run_btn = gr.Button("Create Sprite Sheet", variant="primary")

        with gr.Column():
            sheet_output = gr.Image(label="Sprite sheet", type="filepath", format="png")
            metadata_output = gr.Code(label="Frame metadata (JSON)", language="json")

    run_btn.click(
        video_to_sprite_sheet,
        inputs=[video_input, frame_count, cols, rows, model, alpha_matting, trim_padding, output_scale],
        outputs=[sheet_output, metadata_output],
    )

if __name__ == "__main__":
    demo.launch()
