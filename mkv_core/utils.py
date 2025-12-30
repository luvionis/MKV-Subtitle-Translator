import os
import sys
import re
import subprocess
import logging
from pathlib import Path
from typing import List

# --- Configuration & Constants ---
log = logging.getLogger("MKV_Translator")

# --- Regex Patterns ---
SRT_TIME_RE = re.compile(r"\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}")
TAG_ANGLE_RE = re.compile(r"<[^>]+>")
TAG_BRACE_RE = re.compile(r"\{[^}]*\}")
SPACES_RE = re.compile(r"\s+")
PLACEHOLDER_PATTERN = re.compile(r"(\d+)__MKV_PH__")

def run_command(cmd: List[str], check: bool = True) -> str:
    """Run a subprocess command and return combined stdout/stderr."""
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8'
        )
        output = proc.stdout + proc.stderr
        if check and proc.returncode != 0:
            raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{output}")
        return output
    except FileNotFoundError:
        if check:
            raise RuntimeError(f"Executable not found: {cmd[0]}")
        return ""

def check_dependencies():
    """Ensure ffmpeg and ffprobe are available."""
    if run_command(["ffmpeg", "-version"], check=False) == "" or \
       run_command(["ffprobe", "-version"], check=False) == "":
        log.error("FFmpeg tools (ffmpeg, ffprobe) are missing. Please install them.")
        sys.exit(1)

def find_mkv_files(cwd: str = ".") -> List[str]:
    """Return list of MKV files in directory."""
    return sorted([str(p) for p in Path(cwd).glob("*.mkv")])

def safe_remove(path: Path):
    """Safely remove a file if it exists."""
    try:
        if path.exists() and path.is_file():
            path.unlink()
            log.debug(f"Removed: {path}")
    except Exception as e:
        log.warning(f"Failed to delete {path}: {e}")
