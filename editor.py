"""Simple video trim editor: select a clip, preview, export sprite sheet + GIF."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import gradio as gr
from video_sprite import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_SCALE,
    FRAME_COUNT,
    get_video_info,
    preview_frame,
    process_clip,
    save_png_hq,
    sprite_grid_size,
)


def timeline_bar(start: float, end: float, duration: float) -> str:
    if duration <= 0:
        return "<div style='color:#888;'>Upload a video to see the timeline.</div>"

    start_pct = max(0.0, min(100.0, (start / duration) * 100))
    end_pct = max(0.0, min(100.0, (end / duration) * 100))
    width_pct = max(0.5, end_pct - start_pct)

    return f"""
    <div style="margin: 4px 0 8px;">
      <div style="position:relative;height:28px;background:#2a2a2a;border-radius:6px;overflow:hidden;">
        <div style="position:absolute;left:{start_pct:.2f}%;width:{width_pct:.2f}%;height:100%;
          background:linear-gradient(90deg,#3b82f6,#60a5fa);border-radius:4px;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:12px;color:#888;margin-top:4px;">
        <span>0.0s</span>
        <span style="color:#93c5fd;">Selected: {start:.2f}s → {end:.2f}s ({max(0, end - start):.2f}s)</span>
        <span>{duration:.2f}s</span>
      </div>
    </div>
    """


def selection_info(start: float, end: float, frame_count: int, duration: float) -> str:
    clip_len = max(0.0, end - start)
    cols, rows = sprite_grid_size(int(frame_count))
    return (
        f"**Clip:** {start:.2f}s – {end:.2f}s ({clip_len:.2f}s)  \n"
        f"**Frames:** {int(frame_count)}  \n"
        f"**Sprite grid:** {cols}×{rows}  \n"
        f"**Video length:** {duration:.2f}s"
    )


def on_video_upload(video_path: str | None):
    if not video_path:
        return (
            gr.update(maximum=10, value=0),
            gr.update(maximum=10, value=10),
            gr.update(maximum=10, value=0),
            timeline_bar(0, 0, 0),
            selection_info(0, 0, FRAME_COUNT, 0),
            None,
            0.0,
        )

    info = get_video_info(Path(video_path))

    return (
        gr.update(maximum=info.duration, value=0, step=0.05),
        gr.update(maximum=info.duration, value=info.duration, step=0.05),
        gr.update(maximum=info.duration, value=0, step=0.05),
        timeline_bar(0, info.duration, info.duration),
        selection_info(0, info.duration, FRAME_COUNT, info.duration),
        preview_frame(info.path, 0),
        info.duration,
    )


def clamp_range(start: float, end: float, duration: float) -> tuple[float, float]:
    if duration <= 0:
        return 0.0, 0.0
    start = max(0.0, min(float(start), duration))
    end = max(0.0, min(float(end), duration))
    if end < start:
        end = start
    if end == start and duration > 0:
        end = min(start + 0.05, duration)
    return start, end


def on_range_change(
    video_path: str | None,
    start: float,
    end: float,
    frame_count: int,
    duration: float,
):
    start, end = clamp_range(start, end, duration)
    return (
        timeline_bar(start, end, duration),
        selection_info(start, end, frame_count, duration),
        start,
        end,
    )


def on_scrub(
    video_path: str | None,
    scrub_time: float,
    start: float,
    end: float,
    duration: float,
):
    if not video_path:
        return None
    scrub_time = max(start, min(float(scrub_time), end))
    return preview_frame(Path(video_path), scrub_time)


def on_preview_selection(
    video_path: str | None,
    start: float,
    end: float,
    frame_count: int,
    duration: float,
):
    if not video_path:
        return None, timeline_bar(0, 0, 0), selection_info(0, 0, frame_count, duration)

    start, end = clamp_range(start, end, duration)
    mid = (start + end) / 2
    preview = preview_frame(Path(video_path), mid)
    return (
        preview,
        timeline_bar(start, end, duration),
        selection_info(start, end, frame_count, duration),
    )


def generate_outputs(
    video_path: str | None,
    start: float,
    end: float,
    frame_count: int,
    model: str,
    alpha_matting: bool,
    trim_padding: int,
    output_scale: float,
    duration: float,
    progress=gr.Progress(track_tqdm=False),
):
    if not video_path:
        raise gr.Error("Upload a video first.")

    start, end = clamp_range(start, end, duration)
    frame_count = int(frame_count)
    if frame_count < 1:
        raise gr.Error("Frame count must be at least 1.")

    progress(0, desc="Extracting frames...")
    input_path = Path(video_path)

    def report_progress(done: int, total: int):
        progress(done / total, desc=f"Removing backgrounds ({done}/{total})...")

    sheet, metadata, gif_path, _ = process_clip(
        input_path,
        start,
        end,
        frame_count,
        model,
        alpha_matting,
        240,
        10,
        10,
        int(trim_padding),
        output_scale=float(output_scale),
        progress_callback=report_progress,
    )

    progress(0.95, desc="Saving outputs...")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as sheet_tmp:
        save_png_hq(sheet, sheet_tmp.name)
        sheet_path = sheet_tmp.name

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w", encoding="utf-8") as meta_tmp:
        json.dump(metadata, meta_tmp, indent=2)
        meta_path = meta_tmp.name

    progress(1.0, desc="Done!")
    return sheet_path, str(gif_path), sheet_path, str(gif_path), meta_path, json.dumps(metadata, indent=2)


with gr.Blocks(title="Video Sprite Editor") as demo:
    duration_state = gr.State(0.0)

    gr.Markdown(
        "# Video Sprite Editor\n"
        "Upload a video, **drag the timeline** to select the clip you want, "
        "set the **frame count**, then export a **sprite sheet** and **GIF** with backgrounds removed."
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            video_input = gr.Video(label="Source video", sources=["upload"])

            gr.Markdown("### Timeline — select clip range")
            timeline_html = gr.HTML(timeline_bar(0, 0, 0))

            with gr.Row():
                start_slider = gr.Slider(
                    0,
                    10,
                    value=0,
                    step=0.05,
                    label="Start (s)",
                    interactive=True,
                )
                end_slider = gr.Slider(
                    0,
                    10,
                    value=10,
                    step=0.05,
                    label="End (s)",
                    interactive=True,
                )

            scrub_slider = gr.Slider(
                0,
                10,
                value=0,
                step=0.05,
                label="Preview scrub (drag to see frame)",
                interactive=True,
            )

            selection_md = gr.Markdown(selection_info(0, 0, FRAME_COUNT, 0))

            frame_count = gr.Slider(
                1,
                64,
                value=FRAME_COUNT,
                step=1,
                label="Sprite frame count",
            )

            with gr.Accordion("Quality", open=True):
                output_scale = gr.Slider(
                    1,
                    4,
                    value=DEFAULT_OUTPUT_SCALE,
                    step=0.5,
                    label="Output scale (2 = double resolution)",
                )
                model = gr.Dropdown(
                    choices=[
                        ("BiRefNet General (best)", "birefnet-general"),
                        ("BiRefNet Portrait", "birefnet-portrait"),
                    ],
                    value=DEFAULT_MODEL,
                    label="Background removal model",
                )
                alpha_matting = gr.Checkbox(
                    label="Alpha matting (softer edges; turn off if sparkles remain)",
                    value=False,
                )
                trim_padding = gr.Slider(0, 32, value=4, step=1, label="Sprite trim padding")

            generate_btn = gr.Button("Generate Sprite Sheet + GIF", variant="primary", size="lg")

        with gr.Column(scale=1):
            preview_image = gr.Image(label="Frame preview", type="pil", height=320)
            sheet_output = gr.Image(label="Sprite sheet", type="filepath", format="png", height=280)
            gif_output = gr.Image(label="Animated GIF", type="filepath", format="gif", height=200)
            with gr.Row():
                sheet_download = gr.File(label="Download sprite sheet")
                gif_download = gr.File(label="Download GIF")
                meta_download = gr.File(label="Download metadata JSON")
            metadata_output = gr.Code(label="Sprite metadata", language="json", lines=10)

    video_input.change(
        on_video_upload,
        inputs=[video_input],
        outputs=[
            start_slider,
            end_slider,
            scrub_slider,
            timeline_html,
            selection_md,
            preview_image,
            duration_state,
        ],
    )

    range_inputs = [video_input, start_slider, end_slider, frame_count, duration_state]
    range_outputs = [timeline_html, selection_md, start_slider, end_slider]

    start_slider.release(on_range_change, inputs=range_inputs, outputs=range_outputs)
    end_slider.release(on_range_change, inputs=range_inputs, outputs=range_outputs)
    frame_count.change(on_range_change, inputs=range_inputs, outputs=range_outputs[:2])

    scrub_slider.change(
        on_scrub,
        inputs=[video_input, scrub_slider, start_slider, end_slider, duration_state],
        outputs=[preview_image],
    )

    preview_btn = gr.Button("Preview middle of selection", size="sm")
    preview_btn.click(
        on_preview_selection,
        inputs=[video_input, start_slider, end_slider, frame_count, duration_state],
        outputs=[preview_image, timeline_html, selection_md],
    )

    generate_btn.click(
        generate_outputs,
        inputs=[
            video_input,
            start_slider,
            end_slider,
            frame_count,
            model,
            alpha_matting,
            trim_padding,
            output_scale,
            duration_state,
        ],
        outputs=[
            sheet_output,
            gif_output,
            sheet_download,
            gif_download,
            meta_download,
            metadata_output,
        ],
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
