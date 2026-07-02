"""ComfyUI Speech Bubble Detector prestartup script."""

from pathlib import Path
from comfy_env import setup_env, copy_files

setup_env()

SCRIPT_DIR = Path(__file__).resolve().parent
COMFYUI_DIR = SCRIPT_DIR.parent.parent
ASSETS_DIR = SCRIPT_DIR / "assets"

# Original comfyui-sam3 copies assets to ComfyUI input. This fork keeps it safe
# when assets are not included in a minimal package.
if ASSETS_DIR.exists():
    copy_files(ASSETS_DIR, COMFYUI_DIR / "input")
