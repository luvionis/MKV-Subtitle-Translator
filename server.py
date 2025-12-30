
import os
import sys
import re
import time
import json
import logging
import requests
import subprocess
import threading
import queue
import shutil
from pathlib import Path
from typing import List, Tuple, Optional, Any, Dict, Generator, Union
import gradio as gr

# --- Import from MKV Core Package ---
try:
    from mkv_core.utils import (
        run_command, check_dependencies, safe_remove,
        SRT_TIME_RE, TAG_ANGLE_RE, TAG_BRACE_RE, SPACES_RE, PLACEHOLDER_PATTERN
    )
    from mkv_core.processor import SubtitleProcessor
    from mkv_core.translators import LocalModelTranslator, LLMTranslator
except ImportError:
    sys.path.append(str(Path(__file__).parent))
    from mkv_core.utils import (
        run_command, check_dependencies, safe_remove,
        SRT_TIME_RE, TAG_ANGLE_RE, TAG_BRACE_RE, SPACES_RE, PLACEHOLDER_PATTERN
    )
    from mkv_core.processor import SubtitleProcessor
    from mkv_core.translators import LocalModelTranslator, LLMTranslator

# --- Configuration & Logging ---
LOG_FORMAT = "%(asctime)s %(levelname)s: %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
log = logging.getLogger("MKV_Sunset_Gold")

# Optimization for CPU-based MarianMT
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HAVE_HF_HUB = False
try:
    from huggingface_hub import snapshot_download
    HAVE_HF_HUB = True
except ImportError:
    pass

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)

def list_local_models():
    models = []
    try:
        for d in MODELS_DIR.iterdir():
            if d.is_dir() and (d / "config.json").exists():
                models.append(d.name)
    except: pass
    return sorted(models)

def check_models_present():
    return len(list_local_models()) > 0

# --- GUI State Management ---

class MKVState:
    def __init__(self):
        self.config_file = Path("config.json")
        self.log_buffer = []
        self.processing = False
        self.load_config()

    def load_config(self):
        if self.config_file.exists():
            try: self.config = json.loads(self.config_file.read_text())
            except: self.config = {}
        else: self.config = {}

    def save_config(self):
        try:
            self.config_file.write_text(json.dumps(self.config, indent=4))
        except: pass

    def add_log(self, msg, replace=False):
        if not replace:
            timestamp = time.strftime("%H:%M:%S")
            self.log_buffer.append(f"[{timestamp}] {msg}")
        else:
            if self.log_buffer and ("Translating:" in self.log_buffer[-1] or "LLM Processing:" in self.log_buffer[-1]):
                self.log_buffer[-1] = msg 
            else:
                self.log_buffer.append(msg)

        if len(self.log_buffer) > 1000: self.log_buffer.pop(0)

    def get_logs(self):
        return "\n".join(self.log_buffer)

    def clear_logs(self):
        self.log_buffer = []

state = MKVState()

# --- Core Logic (Threaded) ---

def process_file_sync(file_path: str, settings: Dict, log_queue: queue.Queue, is_upload: bool) -> Optional[str]:
    """
    Synchronous processing function intended to run in a worker thread.
    Puts execution logs and status updates into log_queue.
    Returns the path of the final output file if successful, else None.
    """
    p = Path(file_path)
    if not p.exists():
        log_queue.put(f"❌ Error: File not found {file_path}")
        return None

    ext = p.suffix.lower().strip('.')
    is_video = ext == 'mkv'
    
    ffmpeg = "ffmpeg"
    ffprobe = "ffprobe"

    # 1. Extraction if MKV
    extracted_path = p
    fmt = ext
    if is_video:
        log_queue.put(f"🔍 Analyzing Media Cabinet: {p.name}")
        cmd = [ffprobe, "-v", "error", "-select_streams", "s", "-show_entries", "stream=index,codec_name:stream_tags=language", "-of", "csv=p=0", str(p)]
        streams_out = run_command(cmd, check=False)
        streams = []
        for line in streams_out.splitlines():
            parts = line.split(',')
            if len(parts) >= 2: streams.append((parts[0], parts[1], parts[2] if len(parts)>2 else "?"))
        
        if not streams:
            log_queue.put(f"⚠️ No subtitle streams detected in {p.name}.")
            return None

        sid, codec, lang = streams[0]
        pref = settings.get('pref_lang', '').lower()
        if pref:
            for s in streams:
                if pref in s[2].lower(): sid, codec, lang = s; break

        fmt = "ass"
        if "srt" in codec.lower() or "subrip" in codec.lower(): fmt = "srt"
        elif "vtt" in codec.lower(): fmt = "vtt"

        extracted_path = p.parent / f"{p.stem}.original.{fmt}"
        log_queue.put(f"⛏️ Extracting Stream #{sid} ({lang})...")
        run_command([ffmpeg, "-y", "-i", str(p), "-map", f"0:{sid}", "-c:s", "ass" if fmt=="ass" else "srt" if fmt=="srt" else "webvtt", str(extracted_path)])

    # 2. Translation
    processor = SubtitleProcessor(fmt)
    raw_content = extracted_path.read_text(encoding="utf-8", errors="replace")
    blocks = processor.split_blocks(raw_content)
    lines_to_tr, placeholder_blocks, id_map = processor.prepare_translation_data(blocks)
    
    if not any(l.split('-',1)[1].strip() for l in lines_to_tr):
        log_queue.put("✅ Content already fully valid or empty. Cleanup.")
        if is_video: safe_remove(extracted_path)
        return None

    log_queue.put(f"🧠 Loading Neural Engine...")
    try:
        if settings['engine'] == 'local':
            translator = LocalModelTranslator(settings['model_path'], settings['target_code'])
        else:
            translator = LLMTranslator(settings['api_base'], settings['model_name'], settings['target_lang'])
    except Exception as e:
        log_queue.put(f"❌ Engine Start Failed: {e}")
        return None

    log_queue.put("⏳ Starting Neural Translation...")
    
    def progress_callback(msg):
        if msg.strip():
            # Send a distinctive tuple or just string? String is fine if we detect it.
            # But let's use a special prefix or just handle it in main state.
            log_queue.put(("PROGRESS", msg))

    try:
        translated_lines = translator.translate(lines_to_tr, progress_cb=progress_callback)
    except Exception as e:
         log_queue.put(f"❌ Translation Error: {e}")
         return None

    if not translated_lines:
        log_queue.put("❌ Translation Failed or Aborted.")
        return None

    tr_map = {l.split('-',1)[0].strip(): l.split('-',1)[1].strip() for l in translated_lines if '-' in l}
    final_blocks = processor.inject_translations(placeholder_blocks, tr_map)
    
    # 3. Save Output
    out_fmt = settings.get('force_fmt', 'Original')
    final_ext = fmt
    if out_fmt == 'Force SRT': final_ext = 'srt'
    elif out_fmt == 'Force ASS': final_ext = 'ass'

    temp_out = p.parent / f"{p.stem}.translated_temp.{fmt}"
    processor.write_file(final_blocks, temp_out)
    
    # Determine Final Path
    if is_upload:
        # Saved to outputs/ directory
        final_path = OUTPUTS_DIR / f"{p.stem}_translated.{final_ext}"
    else:
        # Saved next to original file
        final_path = p.parent / f"{p.stem}_translated.{final_ext}"

    if final_ext != fmt:
        run_command([ffmpeg, "-y", "-i", str(temp_out), str(final_path)])
        safe_remove(temp_out)
    else:
        # Move if different dir, rename if same
        shutil.move(str(temp_out), str(final_path))

    if is_video: safe_remove(extracted_path)
    
    log_queue.put(f"💾 Saved to: {final_path.absolute()}")
    log_queue.put(f"✨ Session Finalized: {final_path.name}")
    return str(final_path)

# --- Sunset Gold CSS ---

CSS = """
.gradio-container {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    color: #e2e8f0;
}
.primary-btn {
    background: linear-gradient(90deg, #f59e0b 0%, #ea580c 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    color: white !important;
    font-weight: bold !important;
    transition: all 0.3s ease !important;
}
.primary-btn:hover {
    filter: brightness(1.1);
    transform: translateY(-2px);
    box-shadow: 0 4px 15px rgba(245, 158, 11, 0.4);
}
.settings-group {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
}
.warning-box {
    background: #451a03 !important;
    border: 1px solid #f59e0b !important;
    padding: 15px;
    border-radius: 10px;
    margin-bottom: 20px;
}
.log-box textarea {
    font-family: 'Consolas', 'Monaco', monospace !important;
    background: #020617 !important;
    color: #fbbf24 !important;
    border: 1px solid #334155 !important;
    font-size: 13px !important;
}
"""

def build_gui():
    with gr.Blocks(title="MKV Subtitle Translator", css=CSS) as demo:
        gr.Markdown("# MKV Subtitle Translator")
        
        has_models = check_models_present()
        
        # --- Startup Check Section ---
        with gr.Group(visible=not has_models, elem_classes="warning-box") as startup_warning:
            gr.Markdown("### ⚠️ Setup Required: No Local Models Found")
            gr.Markdown("To use the Local Neural engine, you must download a model. We recommend `facebook/nllb-200-distilled-600M`.")
            with gr.Row():
                quick_dl_btn = gr.Button("⬇️ Download Default Model Now", variant="primary")
                quick_dl_status = gr.Markdown("")

        with gr.Tabs() as tabs:
            with gr.Tab("🎯 Main Hub"):
                with gr.Row():
                    # LEFT COLUMN
                    with gr.Column(scale=2):
                        
                        # 1. Target Identity (Language)
                        with gr.Group(elem_classes="settings-group"):
                            gr.Markdown("### 🌍 Target Identity")
                            with gr.Row():
                                lang_select = gr.Dropdown(["Turkish (tur_Latn)", "English (eng_Latn)", "German (deu_Latn)", "French (fra_Latn)", "Spanish (spa_Latn)", "Other"], 
                                                         label="Target Language", value="Turkish (tur_Latn)")
                                custom_code = gr.Textbox(label="Manual ISO", visible=False)
                            lang_select.change(lambda l: gr.update(visible=l=="Other"), lang_select, custom_code)

                        # 2. Data Ingestion
                        with gr.Group(elem_classes="settings-group"):
                            gr.Markdown("### 📂 Data Ingestion")
                            mode_radio = gr.Radio(["Single File", "Batch Folder"], label="Workflow Mode", value="Single File")
                            with gr.Row(visible=True) as single_row:
                                file_picker = gr.File(label="Upload Media/Sub")
                            with gr.Row(visible=False) as batch_row:
                                folder_path = gr.Textbox(label="Directory Path", placeholder="/absolute/path")
                                recursive_chk = gr.Checkbox(label="Deep Scan")
                        
                        # 3. Neural Engine Selection
                        with gr.Group(elem_classes="settings-group"):
                            gr.Markdown("### 🧠 AI Engine")
                            engine_radio = gr.Radio(["Local Neural", "External API"], label="Core Type", value="Local Neural")
                            with gr.Row(visible=True) as local_box:
                                model_dropdown = gr.Dropdown(choices=list_local_models(), label="Active Model", interactive=True)
                            with gr.Row(visible=False) as api_box:
                                api_url = gr.Textbox(label="Proxy Endpoint", value="http://localhost:11434")
                                model_name = gr.Textbox(label="Remote Model", value="gemma2")
                            
                            engine_radio.change(lambda r: [gr.update(visible=r == "Local Neural"), gr.update(visible=r != "Local Neural")], 
                                               engine_radio, [local_box, api_box])

                        # 4. Extraction
                        with gr.Group(elem_classes="settings-group"):
                            gr.Markdown("### 🛠️ Extraction & Export")
                            with gr.Row():
                                out_mode = gr.Dropdown(["Subtitle Only", "Merge (Clean)", "MP4 Output"], label="Format Logic", value="Subtitle Only")
                                force_fmt = gr.Dropdown(["Original", "Force SRT", "Force ASS"], label="Syntax Target", value="Original")
                                pref_lang = gr.Textbox(label="Priority Stream", placeholder="jpn, eng")

                        start_btn = gr.Button("🚀 INITIATE NEURAL SYNC", variant="primary", elem_classes="primary-btn")
                        stop_btn = gr.Button("🛑 ABORT ALL")
                        
                        gr.Markdown("<br>")
                        with gr.Group(elem_classes="settings-group"):
                            gr.Markdown("### 📥 Neural Result Output")
                            download_file = gr.File(label="Ready for Download", interactive=False)

                    # RIGHT COLUMN
                    with gr.Column(scale=3):
                        gr.Markdown("### ⚡ Live Telemetry")
                        status_label = gr.Markdown("Status: **Awaiting Input...**")
                        log_box = gr.Textbox(label="Neural Sequence Logs", lines=35, interactive=False, elem_classes="log-box")

                mode_radio.change(lambda m: [gr.update(visible=m=="Single File"), gr.update(visible=m=="Batch Folder")], 
                                 mode_radio, [single_row, batch_row])

            with gr.Tab("⚙️ Advanced Settings"):
                 with gr.Group(elem_classes="settings-group"):
                    gr.Markdown("### 🚀 Optimization Layer")
                    batch_size = gr.Slider(1, 128, value=32, step=1, label="H/W Throughput (Calculated Automatically if 0)")

            with gr.Tab("📦 Vault Manager"):
                hf_repo = gr.Textbox(label="HuggingFace Source ID")
                dl_btn = gr.Button("⬇️ Synchronize to Vault")
                dl_status = gr.Markdown("Vault: **Static**")
                refresh_hub = gr.Button("🔄 Rescan Physical Storage")
                model_table = gr.Dataframe(headers=["Alias", "Anchor Path"], datatype=["str", "str"], 
                                          value=[[d.name, str(d.absolute())] for d in MODELS_DIR.iterdir() if d.is_dir() and (d / "config.json").exists()])
                refresh_hub.click(lambda: [[d.name, str(d.absolute())] for d in MODELS_DIR.iterdir() if d.is_dir() and (d / "config.json").exists()], None, model_table)

        # --- Logic ---

        def download_hf_wrapper(repo):
            try:
                dest = MODELS_DIR / repo.replace("/", "_")
                snapshot_download(repo_id=repo, local_dir=dest, local_dir_use_symlinks=False)
                new_models = list_local_models()
                return f"Fetched: {repo}. Please refresh the list.", gr.update(choices=new_models), gr.update(visible=False)
            except Exception as e: return f"Error: {e}", gr.update(), gr.update(visible=True)

        def quick_download():
            return download_hf_wrapper("facebook/nllb-200-distilled-600M")

        dl_btn.click(download_hf_wrapper, hf_repo, [dl_status, model_dropdown, startup_warning])
        quick_dl_btn.click(quick_download, None, [quick_dl_status, model_dropdown, startup_warning])

        def run_translation_gen(mode, f_obj, b_path, recursive, lang, code, engine, m_alias, api, m_name, o_mode, f_fmt, p_lang, m_batch):
            state.processing = True
            state.clear_logs()
            
            # Save config
            state.config.update({
                'language': lang, 'custom_code': code, 'engine': 'local' if engine == "Local Neural" else 'llm',
                'model_path': m_alias, 'api_url': api, 'ollama_model': m_name,
                'output_mode': o_mode, 'force_fmt': f_fmt, 'pref_lang': p_lang, 'batch_size': m_batch
            })
            state.save_config()
            
            state.add_log("🌅 Neural sequence initiated...")
            state.add_log(f"🧠 Engine: {engine}")
            if engine == "Local Neural":
                 state.add_log(f"📚 Model: {m_alias}")
            
            yield "Calibrating...", state.get_logs(), None

            # Prepare Input
            path = f_obj.name if mode == "Single File" and f_obj else b_path
            if not path or not os.path.exists(path):
                yield "❌ Error: Input Invalid", state.get_logs(), None
                return

            resolved_model = str(MODELS_DIR / m_alias) if m_alias else ""
            t_code = code if lang == "Other" else lang.split("(")[-1].strip(")")
            t_lang = "Custom" if lang == "Other" else lang.split("(")[0].strip()
            
            settings = {
                'engine': 'local' if engine == "Local Neural" else 'llm',
                'model_path': resolved_model, 'target_code': t_code, 'target_lang': t_lang,
                'api_base': api, 'model_name': m_name, 'force_fmt': f_fmt, 'pref_lang': p_lang
            }

            try: check_dependencies()
            except: pass

            files = [path] if mode == "Single File" else sorted([str(f) for f in Path(path).glob("**/*.mkv" if recursive else "*.mkv")])
            total_files = len(files)
            last_file_path = None

            # Threaded Execution Setup
            log_queue = queue.Queue()
            
            def worker():
                for i, f in enumerate(files):
                    if not state.processing: break
                    log_queue.put(f"💎 Syncing File {i+1}/{total_files}: {Path(f).name}")
                    
                    # Run sync process
                    res_path = process_file_sync(f, settings, log_queue, mode=="Single File")
                    if res_path:
                        log_queue.put(("FINAL", res_path))
                
                log_queue.put("DONE")

            t = threading.Thread(target=worker)
            t.start()
            
            # Main Loop (Yielding)
            while True:
                try:
                    # Get from queue (non-blockingish)
                    # We wait short time to yield frequently
                    msg = log_queue.get(timeout=0.05)
                    
                    if msg == "DONE":
                        break
                    
                    if isinstance(msg, tuple) and msg[0] == "PROGRESS":
                        # msg[1] is "Translating: ..."
                        state.add_log(msg[1], replace=True)
                    elif isinstance(msg, tuple) and msg[0] == "FINAL":
                        last_file_path = msg[1]
                        # Don't add to log, just update file output
                    else:
                        state.add_log(str(msg))
                    
                    yield "Processing...", state.get_logs(), last_file_path
                    
                except queue.Empty:
                    if not t.is_alive(): break
                    yield "Processing...", state.get_logs(), last_file_path
            
            state.processing = False
            state.add_log("🌄 NEURAL SYNC COMPLETE.")
            yield "Concluded", state.get_logs(), last_file_path

        start_btn.click(run_translation_gen, 
                       [mode_radio, file_picker, folder_path, recursive_chk, lang_select, custom_code, engine_radio, model_dropdown, api_url, model_name, out_mode, force_fmt, pref_lang, batch_size],
                       [status_label, log_box, download_file])
        
        stop_btn.click(lambda: setattr(state, 'processing', False), None, status_label)

    return demo

if __name__ == "__main__":
    gui = build_gui()
    gui.launch(server_name="0.0.0.0", server_port=8001, share=False)
