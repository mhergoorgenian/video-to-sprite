# Video to Sprite Sheet

Remove video backgrounds and export transparent sprite sheets for game engines.

## Features

- Extract frames from video
- BiRefNet background removal per frame
- Configurable grid layout (default 4×4, 16 frames)
- JSON metadata with frame bounds
- Gradio web UI and CLI

## Setup

```bash
pip install -r requirements.txt
python app.py
```

## CLI

```bash
python video_sprite.py input.mp4 -o spritesheet.png
```
