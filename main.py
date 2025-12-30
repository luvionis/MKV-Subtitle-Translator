#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MKV Subtitle Translator (MarianMT + LLM Support)
------------------------------------------------
Author: Antigravity (Refactored from original)
"""

import os
import sys
import re
import time
import json
import shutil
import logging
import requests
from pathlib import Path
from typing import List, Tuple, Optional, Any, Dict

# --- Import from MKV Core Package ---
try:
    from mkv_core.utils import (
        run_command, check_dependencies, find_mkv_files, safe_remove
    )
    from mkv_core.processor import SubtitleProcessor
    from mkv_core.translators import LocalModelTranslator, LLMTranslator
except ImportError:
    sys.path.append(str(Path(__file__).parent))
    from mkv_core.utils import (
        run_command, check_dependencies, find_mkv_files, safe_remove
    )
    from mkv_core.processor import SubtitleProcessor
    from mkv_core.translators import LocalModelTranslator, LLMTranslator


# --- Configuration & Constants ---
LOG_FORMAT = "%(asctime)s %(levelname)s: %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
log = logging.getLogger("MKV_Translator")

# Optimization for CPU-based MarianMT
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

try:
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
        QLabel, QLineEdit, QPushButton, QComboBox, QTextEdit, 
        QFileDialog, QListWidget, QGroupBox, QStackedWidget, 
        QMessageBox, QTabWidget, QCheckBox, QSpinBox, QFormLayout, QInputDialog
    )
    from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject
    from PyQt6.QtGui import QFont, QIcon, QColor, QPalette, QAction, QTextCursor
    HAVE_PYQT = True
except ImportError:
    HAVE_PYQT = False

try:
    from huggingface_hub import snapshot_download
    HAVE_HF_HUB = True
except ImportError:
    HAVE_HF_HUB = False

# --- Worker Threads ---

class DownloadWorker(QThread):
    log_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(str) # downloaded path
    error_signal = pyqtSignal(str)

    def __init__(self, repo_id, local_dir):
        super().__init__()
        self.repo_id = repo_id
        self.local_dir = local_dir

    def run(self):
        self.log_signal.emit(f"Downloading {self.repo_id}...")
        try:
            if not HAVE_HF_HUB:
                raise ImportError("huggingface_hub not installed.")
            
            snapshot_download(
                repo_id=self.repo_id,
                local_dir=self.local_dir,
                local_dir_use_symlinks=False
            )
            self.finished_signal.emit(str(self.local_dir))
        except Exception as e:
            self.error_signal.emit(str(e))

class TranslationWorker(QThread):
    log_signal = pyqtSignal(str)
    progress_text_signal = pyqtSignal(str) # For rapid updates (Translating: ...)
    finished_signal = pyqtSignal()
    error_signal = pyqtSignal(str)

    def __init__(self, settings: Dict, files: List[str]):
        super().__init__()
        self.settings = settings
        self.files = files
        self.is_running = True

    def shift_time_srt(self, match, offset_ms):
        def time_to_ms(h, m, s, ms): return (int(h)*3600 + int(m)*60 + int(s))*1000 + int(ms)
        def ms_to_time(ms):
            ms = max(0, ms)
            h, r = divmod(ms, 3600000)
            m, r = divmod(r, 60000)
            s, ms = divmod(r, 1000)
            return f"{h:02}:{m:02}:{s:02},{ms:03}"
        
        start_str, end_str = match.group(0).split('-->')
        
        sh, sm, ss, sms = re.split(r'[:,\s]', start_str.strip())
        start_ms = time_to_ms(sh, sm, ss, sms) + offset_ms
        
        eh, em, es, ems = re.split(r'[:,\s]', end_str.strip())
        end_ms = time_to_ms(eh, em, es, ems) + offset_ms
        
        return f"{ms_to_time(start_ms)} --> {ms_to_time(end_ms)}"

    def shift_time_ass(self, match, offset_ms):
        content = match.group(0)
        parts = content.split(',', 9)
        if len(parts) < 10: return content
        
        def time_to_ms(t_str):
            h, m, s = t_str.split(':')
            s, cs = s.split('.')
            return (int(h)*3600 + int(m)*60 + int(s))*1000 + int(cs)*10
            
        def ms_to_time(ms):
            ms = max(0, ms)
            h, r = divmod(ms, 3600000)
            m, r = divmod(r, 60000)
            s, ms = divmod(r, 1000)
            cs = ms // 10
            return f"{int(h)}:{int(m):02}:{int(s):02}.{int(cs):02}"

        try:
            parts[1] = ms_to_time(time_to_ms(parts[1]) + offset_ms)
            parts[2] = ms_to_time(time_to_ms(parts[2]) + offset_ms)
        except: pass
        return ",".join(parts)

    def apply_post_processing(self, blocks: List[List[str]], fmt: str) -> List[List[str]]:
        remove_sdh = self.settings.get('remove_sdh', False)
        offset_ms = self.settings.get('sync_offset', 0)
        
        if not remove_sdh and offset_ms == 0:
            return blocks
            
        sdh_patterns = [r'\[.*?\]', r'\(.*?\)', r'\*.*?\*']
        srt_re = re.compile(r"\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}")
        
        new_blocks = []
        for block in blocks:
            new_block = []
            for line in block:
                new_line = line
                if remove_sdh:
                    if fmt == 'srt' and not srt_re.search(line) and not line.strip().isdigit():
                        for pat in sdh_patterns:
                            new_line = re.sub(pat, '', new_line)
                    elif fmt == 'ass' and line.startswith('Dialogue:'):
                         parts = new_line.split(',', 9)
                         if len(parts) >= 10:
                             txt = parts[9]
                             for pat in sdh_patterns:
                                 txt = re.sub(pat, '', txt)
                             parts[9] = txt
                             new_line = ",".join(parts)

                if offset_ms != 0:
                    if fmt == 'srt':
                        new_line = srt_re.sub(lambda m: self.shift_time_srt(m, offset_ms), new_line)
                    elif fmt == 'ass' and line.startswith('Dialogue:'):
                         new_line = self.shift_time_ass(re.match(r'.*', new_line), offset_ms)

                new_block.append(new_line)
            new_blocks.append(new_block)
            
        return new_blocks

    def run(self):
        self.log_signal.emit(f"Starting Process: {len(self.files)} files.")
        
        try:
            translator = None
            if self.settings['engine'] == 'local':
                translator = LocalModelTranslator(
                    self.settings['model_path'], 
                    self.settings['target_code']
                )
            else:
                translator = LLMTranslator(
                    self.settings['api_base'], 
                    self.settings['model_name'], 
                    self.settings['target_lang']
                )
        except Exception as e:
            self.error_signal.emit(f"Failed to load translator: {e}")
            return

        for i, path_str in enumerate(self.files):
            if not self.is_running: break
            
            p = Path(path_str)
            self.log_signal.emit(f"Processing ({i+1}/{len(self.files)}): {p.name}")
            try:
                if p.suffix.lower() in ['.srt', '.ass', '.vtt']:
                    self.process_subtitle_file(p, translator)
                else:
                    self.process_video_file(p, translator)
            except Exception as e:
                self.log_signal.emit(f"Error processing {p.name}: {e}")
            
        self.log_signal.emit("All tasks completed.")
        self.finished_signal.emit()

    def check_gpu_support(self):
        try:
            out = run_command(["ffmpeg", "-v", "error", "-encoders"], check=False)
            return "h264_nvenc" in out
        except:
            return False
            
    def _progress_callback(self, msg: str):
        """Called by translator backend for real-time progress"""
        if msg.strip():
            self.progress_text_signal.emit(msg)

    def process_subtitle_file(self, sub_path: Path, translator):
        self.log_signal.emit(f"Translating standalone subtitle: {sub_path.name}")
        
        force_fmt = self.settings.get('force_fmt', 'Original')
        curr_ext = sub_path.suffix.lower().strip('.')
        if curr_ext not in ['srt', 'ass', 'vtt']: curr_ext = 'ass'
        
        processor = SubtitleProcessor(curr_ext)
        raw_content = sub_path.read_text(encoding="utf-8", errors="replace")
        blocks = processor.split_blocks(raw_content)
        lines_to_tr, placeholder_blocks, id_map = processor.prepare_translation_data(blocks)
        
        valid_lines = [l for l in lines_to_tr if l.split('-',1)[1].strip()]
        if not valid_lines:
            self.log_signal.emit("Subtitle empty. Skipping.")
            return

        self.log_signal.emit(f"Translating {len(valid_lines)} lines...")
        # PASS CALLBACK HERE
        translated_lines = translator.translate(lines_to_tr, progress_cb=self._progress_callback)
        
        tr_map = {}
        for item in translated_lines:
            if '-' in item:
                k, v = item.split('-', 1)
                tr_map[k.strip()] = v.strip()
        
        final_blocks = processor.inject_translations(placeholder_blocks, tr_map)
        final_blocks = self.apply_post_processing(final_blocks, curr_ext)
        
        out_fmt = curr_ext
        if force_fmt == 'Force SRT': out_fmt = 'srt'
        elif force_fmt == 'Force ASS': out_fmt = 'ass'
        
        temp_out = sub_path.parent / f"{sub_path.stem}_tr_temp.{curr_ext}"
        processor.write_file(final_blocks, temp_out)
        
        final_path = sub_path.parent / f"{sub_path.stem}_translated.{out_fmt}"
        
        if out_fmt != curr_ext:
            self.log_signal.emit(f"Converting {curr_ext} -> {out_fmt}...")
            run_command(["ffmpeg", "-y", "-i", str(temp_out), str(final_path)])
            safe_remove(temp_out)
        else:
            temp_out.rename(final_path)

        self.log_signal.emit(f"Saved: {final_path.name}")

    def process_video_file(self, mkv_path: Path, translator):
        out_dir = mkv_path.parent
        cmd = [
            "ffprobe", "-v", "error", "-select_streams", "s",
            "-show_entries", "stream=index,codec_name:stream_tags=language,title",
            "-of", "csv=p=0", str(mkv_path)
        ]
        meta_out = run_command(cmd, check=False)
        streams = []
        for line in meta_out.splitlines():
            parts = line.strip().split(',')
            if len(parts) >= 2:
                try:
                    idx = int(parts[0])
                    codec = parts[1]
                    lang = parts[2] if len(parts) > 2 else "?"
                    streams.append((idx, codec, lang))
                except: continue
        
        if not streams:
            self.log_signal.emit("No subtitles found.")
            return

        target_stream = streams[0] 
        pref_lang = self.settings.get('pref_lang', '').lower().strip()
        if pref_lang:
            for s in streams:
                if pref_lang in s[2].lower():
                    target_stream = s
                    break
        
        stream_id, codec, lang = target_stream
        self.log_signal.emit(f"Stream #{stream_id} ({codec}/{lang}) selected.")

        fmt = "ass"
        if "srt" in codec.lower() or "subrip" in codec.lower(): fmt = "srt"
        elif "webvtt" in codec.lower(): fmt = "vtt"

        processor = SubtitleProcessor(fmt)
        extracted_path = out_dir / f"{mkv_path.stem}.original.{fmt}"
        
        ffmpeg_cmd = ["ffmpeg", "-y", "-i", str(mkv_path), "-map", f"0:{stream_id}"]
        if fmt == 'ass': ffmpeg_cmd.extend(["-c:s", "ass", str(extracted_path)])
        elif fmt == 'srt': ffmpeg_cmd.extend(["-c:s", "srt", str(extracted_path)])
        else: ffmpeg_cmd.extend(["-c:s", "webvtt", str(extracted_path)])
        run_command(ffmpeg_cmd)
        
        raw_content = extracted_path.read_text(encoding="utf-8", errors="replace")
        blocks = processor.split_blocks(raw_content)
        lines_to_tr, placeholder_blocks, id_map = processor.prepare_translation_data(blocks)
        
        valid_lines = [l for l in lines_to_tr if l.split('-',1)[1].strip()]
        if not valid_lines:
            self.log_signal.emit("Subtitle empty. Skipping.")
            safe_remove(extracted_path)
            return

        self.log_signal.emit(f"Translating {len(valid_lines)} lines...")
        # PASS CALLBACK HERE
        translated_lines = translator.translate(lines_to_tr, progress_cb=self._progress_callback)
        
        tr_map = {}
        for item in translated_lines:
            if '-' in item:
                k, v = item.split('-', 1)
                tr_map[k.strip()] = v.strip()
        
        final_blocks = processor.inject_translations(placeholder_blocks, tr_map)
        final_blocks = self.apply_post_processing(final_blocks, fmt)

        force_fmt = self.settings.get('force_fmt', 'Original')
        out_fmt = fmt
        if force_fmt == 'Force SRT': out_fmt = 'srt'
        elif force_fmt == 'Force ASS': out_fmt = 'ass'
        
        final_sub_path = out_dir / f"{mkv_path.stem}_translated.{out_fmt}"
        
        if out_fmt == fmt:
            processor.write_file(final_blocks, final_sub_path)
        else:
            temp_sub = out_dir / f"{mkv_path.stem}_temp_tr.{fmt}"
            processor.write_file(final_blocks, temp_sub)
            run_command(["ffmpeg", "-y", "-i", str(temp_sub), str(final_sub_path)])
            safe_remove(temp_sub)

        safe_remove(extracted_path)
        self.log_signal.emit(f"Subtitle generated: {final_sub_path.name}")
        
        mode = self.settings.get('output_mode', 'Subtitle Only')
        should_cleanup = self.settings.get('cleanup', False)
        
        if mode == 'Subtitle Only':
            pass 
            
        elif mode == 'Merge (Append)':
            merged_path = out_dir / f"{mkv_path.stem}_merged.mkv"
            self.log_signal.emit("Merging (Append)...")
            merge_cmd = [
                "ffmpeg", "-y", "-i", str(mkv_path), "-i", str(final_sub_path),
                "-map", "0", "-map", "1", 
                "-c", "copy", 
                "-disposition:s:0", "0", 
                "-disposition:s:1", "default",
                str(merged_path)
            ]
            run_command(merge_cmd)
            self.log_signal.emit(f"Merged: {merged_path.name}")
            if should_cleanup: safe_remove(final_sub_path)
            
        elif mode == 'Merge (Clean)':
            clean_path = out_dir / f"{mkv_path.stem}_clean.mkv"
            self.log_signal.emit("Merging (Clean)...")
            merge_cmd = [
                "ffmpeg", "-y", "-i", str(mkv_path), "-i", str(final_sub_path),
                "-map", "0:v", "-map", "0:a", "-map", "1", 
                "-c", "copy", 
                "-disposition:s:0", "default",
                str(clean_path)
            ]
            run_command(merge_cmd)
            self.log_signal.emit(f"Clean Output: {clean_path.name}")
            if should_cleanup: safe_remove(final_sub_path)
            
        elif mode == 'MP4 Output':
            mp4_path = out_dir / f"{mkv_path.stem}.mp4"
            self.log_signal.emit("Converting to MP4...")
            
            has_gpu = self.check_gpu_support()
            v_codec = "h264_nvenc" if has_gpu else "libx264"
            preset = "p4" if has_gpu else "fast"
            if has_gpu: self.log_signal.emit("Using NVIDIA GPU (h264_nvenc).")
            
            cmd_mp4 = ["ffmpeg", "-y", "-i", str(mkv_path), "-i", str(final_sub_path)]
            cmd_mp4.extend(["-map", "0:v", "-map", "0:a", "-map", "1"])
            cmd_mp4.extend(["-c:v", v_codec])
            if has_gpu: cmd_mp4.extend(["-preset", preset])
            
            cmd_mp4.extend(["-c:a", "aac"])
            cmd_mp4.extend(["-c:s", "mov_text"]) 
            
            cmd_mp4.append(str(mp4_path))
            run_command(cmd_mp4)
            self.log_signal.emit(f"MP4 Saved: {mp4_path.name}")
            if should_cleanup: safe_remove(final_sub_path)
        
    def stop(self):
        self.is_running = False

# --- Main Window ---

class MKVMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MKV Subtitle Translator")
        self.resize(1100, 850)
        self.settings_file = Path("config.json")
        self.models_dir = Path("models")
        self.models_dir.mkdir(exist_ok=True)
        
        self.load_settings() 
        self.apply_theme()
        
        # Check models on startup
        self.check_models_startup()
        
        # Central Widget
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(15, 15, 15, 15)
        
        # 1. Header
        header_layout = QHBoxLayout()
        header = QLabel("MKV Subtitle Translator")
        header.setStyleSheet("font-size: 24px; font-weight: bold; color: #4FC3F7;")
        header_layout.addWidget(header)
        header_layout.addStretch()
        
        self.btn_theme = QPushButton("Toggle Theme")
        self.btn_theme.setFixedWidth(100)
        self.btn_theme.clicked.connect(self.toggle_theme)
        header_layout.addWidget(self.btn_theme)
        
        main_layout.addLayout(header_layout)
        
        # 2. Main Tabs
        self.tabs_main = QTabWidget()
        
        # --- TAB: PROCESSING (Sources) ---
        tab_processing = QWidget()
        l_proc = QVBoxLayout(tab_processing)
        
        # --- Language Selection (Moved to Main Screen) ---
        grp_lang = QGroupBox("Target Language")
        l_lang = QHBoxLayout(grp_lang)
        self.combo_lang = QComboBox()
        self.combo_lang.addItems([
            "Turkish (tur_Latn)", "English (eng_Latn)", "German (deu_Latn)", 
            "French (fra_Latn)", "Spanish (spa_Latn)", "Other (Manual)"
        ])
        self.combo_lang.setCurrentText(self.saved_state.get('language', "Turkish (tur_Latn)"))
        # Removed auto-save
        self.combo_lang.currentIndexChanged.connect(self.check_custom_lang)
        
        self.line_custom_code = QLineEdit()
        self.line_custom_code.setPlaceholderText("Code (e.g. tur_Latn)")
        self.line_custom_code.setVisible(False)
        self.line_custom_code.setText(self.saved_state.get('custom_code', ''))
        # Removed auto-save
        
        l_lang.addWidget(QLabel("Convert to:"))
        l_lang.addWidget(self.combo_lang)
        l_lang.addWidget(self.line_custom_code)
        l_proc.addWidget(grp_lang)

        # Inner Tabs for Batch/Single
        self.tabs_source = QTabWidget()
        
        # Batch Sub-Tab
        w_batch = QWidget()
        l_batch = QVBoxLayout(w_batch)
        row_fv = QHBoxLayout()
        self.line_folder = QLineEdit()
        self.line_folder.setPlaceholderText("Select a folder containing MKV files...")
        self.line_folder.setReadOnly(True)
        btn_browse_f = QPushButton("Browse Folder")
        btn_browse_f.clicked.connect(self.browse_folder)
        row_fv.addWidget(self.line_folder)
        row_fv.addWidget(btn_browse_f)
        l_batch.addLayout(row_fv)
        self.chk_recursive = QCheckBox("Scan Subfolders (Recursive)")
        l_batch.addWidget(self.chk_recursive)
        self.list_files = QListWidget()
        l_batch.addWidget(self.list_files)
        self.tabs_source.addTab(w_batch, "Batch Folder")
        
        # Single Sub-Tab
        w_single = QWidget()
        l_single = QVBoxLayout(w_single)
        row_sv = QHBoxLayout()
        self.line_single_file = QLineEdit()
        self.line_single_file.setPlaceholderText("Select Video or Subtitle file...")
        self.line_single_file.setReadOnly(True)
        btn_browse_s = QPushButton("Browse File")
        btn_browse_s.clicked.connect(self.browse_single_file)
        row_sv.addWidget(self.line_single_file)
        row_sv.addWidget(btn_browse_s)
        l_single.addLayout(row_sv)
        l_single.addStretch()
        self.tabs_source.addTab(w_single, "Single File")
        
        l_proc.addWidget(self.tabs_source)
        self.tabs_main.addTab(tab_processing, "Source Selection")
        
        # --- TAB: SETTINGS ---
        tab_settings = QWidget()
        l_set = QVBoxLayout(tab_settings)
        
        # Group: Engine
        grp_engine = QGroupBox("AI Engine")
        l_eng = QVBoxLayout(grp_engine)
        row_eng_sel = QHBoxLayout()
        self.combo_engine = QComboBox()
        self.combo_engine.addItems(["Local Model (Offline)", "Ollama (Beta)"])
        self.combo_engine.setCurrentIndex(self.saved_state.get('engine_idx', 0))
        # Removed auto-save
        self.combo_engine.currentIndexChanged.connect(self.change_engine_ui)
        row_eng_sel.addWidget(QLabel("Engine Type:"))
        row_eng_sel.addWidget(self.combo_engine)
        l_eng.addLayout(row_eng_sel)
        
        self.stack_config = QStackedWidget()
        # Page 0: Local
        p_local = QWidget()
        l_local = QHBoxLayout(p_local)
        l_local.setContentsMargins(0,0,0,0)
        self.line_model_path = QLineEdit()
        self.line_model_path.setText(self.saved_state.get('model_path', ''))
        # Removed auto-save
        btn_mod_browse = QPushButton("Select Path")
        btn_mod_browse.clicked.connect(self.browse_model_path)
        self.combo_local_models = QComboBox()
        self.combo_local_models.currentIndexChanged.connect(
            lambda: self.line_model_path.setText(self.combo_local_models.currentData()) if self.combo_local_models.currentData() else None
        )
        l_local.addWidget(QLabel("Path:"))
        l_local.addWidget(self.line_model_path)
        l_local.addWidget(self.combo_local_models)
        l_local.addWidget(btn_mod_browse)
        self.stack_config.addWidget(p_local)
        
        # Page 1: LLM
        p_llm = QWidget()
        l_llm = QHBoxLayout(p_llm)
        l_llm.setContentsMargins(0,0,0,0)
        self.line_api = QLineEdit(self.saved_state.get('api_url', "http://localhost:11434"))
        self.line_api.textChanged.connect(self.refresh_ollama_models)
        # Removed auto-save
        self.combo_ollama_models = QComboBox()
        self.combo_ollama_models.setEditable(True)
        self.combo_ollama_models.setCurrentText(self.saved_state.get('ollama_model', 'gemma2'))
        # Removed auto-save
        btn_ref_ol = QPushButton("Refresh")
        btn_ref_ol.clicked.connect(self.refresh_ollama_models)
        l_llm.addWidget(QLabel("API:"))
        l_llm.addWidget(self.line_api)
        l_llm.addWidget(QLabel("Model:"))
        l_llm.addWidget(self.combo_ollama_models)
        l_llm.addWidget(btn_ref_ol)
        self.stack_config.addWidget(p_llm)
        
        l_eng.addWidget(self.stack_config)
        l_set.addWidget(grp_engine)
        
        # Group: Output & Advanced
        grp_out = QGroupBox("Output & Advanced")
        l_out = QFormLayout(grp_out)
        
        self.combo_output = QComboBox()
        self.combo_output.addItems([
            "Subtitle Only", "Merge (Clean)", "MP4 Output"
        ])
        self.combo_output.setCurrentText(self.saved_state.get('output_mode', 'Subtitle Only'))
        # Removed auto-save
        
        self.combo_fmt = QComboBox()
        self.combo_fmt.addItems(["Original", "Force SRT", "Force ASS"])
        self.combo_fmt.setCurrentText(self.saved_state.get('force_fmt', 'Original'))
        # Removed auto-save
        
        self.chk_cleanup = QCheckBox("Delete translation file after Merge/MP4 creation")
        self.chk_cleanup.setChecked(self.saved_state.get('cleanup', False))
        # Removed auto-save
        
        self.chk_sdh = QCheckBox("Remove SDH/Hearing Impaired [Noise] (Sound)")
        self.chk_sdh.setChecked(self.saved_state.get('remove_sdh', False))
        # Removed auto-save
        
        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(1, 128)
        self.spin_batch.setValue(self.saved_state.get('batch_size', 16))
        # Removed auto-save

        self.spin_sync = QSpinBox()
        self.spin_sync.setRange(-10000, 10000)
        self.spin_sync.setValue(self.saved_state.get('sync_offset', 0))
        self.spin_sync.setSuffix(" ms")
        # Removed auto-save

        self.line_pref_lang = QLineEdit()
        self.line_pref_lang.setPlaceholderText("e.g. eng, jpn")
        self.line_pref_lang.setText(self.saved_state.get('pref_lang', ''))
        # Removed auto-save
        
        l_out.addRow("Output Mode:", self.combo_output)
        l_out.addRow("Subtitle Format:", self.combo_fmt)
        l_out.addRow("Cleanup:", self.chk_cleanup)
        l_out.addRow("Remove SDH:", self.chk_sdh)
        l_out.addRow("Batch Size:", self.spin_batch)
        l_out.addRow("Sync Offset:", self.spin_sync)
        l_out.addRow("Preferred Lang:", self.line_pref_lang)
        
        l_set.addWidget(grp_out)
        
        # Save Button
        self.btn_save = QPushButton("Save Settings")
        self.btn_save.setFixedHeight(40)
        self.btn_save.setStyleSheet("background-color: #2196F3; font-weight: bold;")
        self.btn_save.clicked.connect(lambda: self.save_state(silent=False))
        l_set.addWidget(self.btn_save)
        
        l_set.addStretch()
        
        self.tabs_main.addTab(tab_settings, "Settings")
        
        # --- TAB: MODEL MANAGER ---
        tab_manager = QWidget()
        l_man = QVBoxLayout(tab_manager)
        row_dl = QHBoxLayout()
        self.line_repo_id = QLineEdit()
        self.line_repo_id.setPlaceholderText("Hugging Face ID (e.g. facebook/nllb-200-distilled-600M)")
        btn_dl = QPushButton("Download")
        btn_dl.clicked.connect(self.download_model)
        row_dl.addWidget(self.line_repo_id)
        row_dl.addWidget(btn_dl)
        l_man.addLayout(row_dl)
        self.list_models = QListWidget()
        l_man.addWidget(QLabel("Installed Models:"))
        l_man.addWidget(self.list_models)
        btn_del = QPushButton("Delete Selected")
        btn_del.setStyleSheet("background-color: #D32F2F;")
        btn_del.clicked.connect(self.delete_model)
        l_man.addWidget(btn_del)
        self.lbl_dl_status = QLabel("Ready")
        l_man.addWidget(self.lbl_dl_status)
        self.tabs_main.addTab(tab_manager, "Model Manager")
        
        main_layout.addWidget(self.tabs_main)
        
        # 4. Action Area
        self.btn_start = QPushButton("START TRANSLATION")
        self.btn_start.setFixedHeight(50)
        self.btn_start.setStyleSheet("font-size: 16px; font-weight: bold; background-color: #4CAF50;")
        self.btn_start.clicked.connect(self.start_process)
        main_layout.addWidget(self.btn_start)
        
        # Progress Bar REMOVED as per request
        
        self.text_log = QTextEdit()
        self.text_log.setReadOnly(True)
        self.text_log.setStyleSheet("font-family: monospace; font-size: 11px;")
        main_layout.addWidget(self.text_log)

        # Init
        self.refresh_local_models()
        self.refresh_ollama_models()

    def check_models_startup(self):
        # Check if models/ has any directory with config.json
        has_models = False
        try:
            for d in self.models_dir.iterdir():
                if d.is_dir() and (d / "config.json").exists():
                    has_models = True
                    break
        except: pass
        
        if not has_models:
            ret = QMessageBox.question(
                self, 
                "Missing Models", 
                "No local models found in 'models/' directory.\nWould you like to download 'facebook/nllb-200-distilled-600M' now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if ret == QMessageBox.StandardButton.Yes:
                self.line_repo_id.setText("facebook/nllb-200-distilled-600M")
                self.download_model()

    def apply_theme(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #2b2b2b; color: #ffffff; }
            QTabWidget::pane { border: 1px solid #444; }
            QTabBar::tab { background: #333; color: #aaa; padding: 8px 15px; border-top-left-radius: 4px; border-top-right-radius: 4px; }
            QTabBar::tab:selected { background: #444; color: #fff; font-weight: bold; }
            QGroupBox { border: 1px solid #555; border-radius: 5px; margin-top: 10px; font-weight: bold; color: #4FC3F7; }
            QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 5px; }
            QLineEdit, QComboBox, QSpinBox { padding: 5px; border-radius: 4px; background: #3b3b3b; color: #fff; border: 1px solid #555; }
            QTextEdit { background: #1e1e1e; color: #ccc; border: 1px solid #444; bottom: 1px solid #555; }
            QPushButton { padding: 6px; border-radius: 4px; background: #007ACC; color: white; border: none; }
            QPushButton:hover { background: #0098FF; }
            QListWidget { background: #3b3b3b; color: white; border: 1px solid #555; }
        """)

    def browse_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Select Folder with MKVs")
        if d:
            self.line_folder.setText(d)
            self.scan_files(d)
            
    def scan_files(self, folder):
        self.list_files.clear()
        p = Path(folder)
        pattern = "**/*.mkv" if self.chk_recursive.isChecked() else "*.mkv"
        mkvs = sorted(list(p.glob(pattern)))
        for m in mkvs:
            self.list_files.addItem(m.name)
        self.log(f"Found {len(mkvs)} MKV files (Recursive: {self.chk_recursive.isChecked()}).")

    def browse_single_file(self):
        f, _ = QFileDialog.getOpenFileName(self, "Select File", "", "Media Files (*.mkv *.mp4 *.srt *.ass *.vtt)")
        if f:
            self.line_single_file.setText(f)
            self.log(f"Selected single file: {Path(f).name}")

    def browse_model_path(self):
        d = QFileDialog.getExistingDirectory(self, "Select Local Model Folder", str(self.models_dir.absolute()))
        if d:
            self.line_model_path.setText(d)

    def refresh_local_models(self):
        self.list_models.clear()
        self.combo_local_models.clear()
        try:
            for d in self.models_dir.iterdir():
                if d.is_dir() and (d / "config.json").exists():
                    self.list_models.addItem(d.name)
                    self.combo_local_models.addItem(d.name, str(d.absolute()))
        except: pass
        if self.combo_local_models.count() > 0:
            self.line_model_path.setText(self.combo_local_models.currentData())

    def refresh_ollama_models(self):
        url = self.line_api.text()
        if not url.startswith("http"): return
        try:
            r = requests.get(f"{url.rstrip('/')}/api/tags", timeout=1)
            if r.status_code == 200:
                models = [m['name'] for m in r.json().get('models', [])]
                self.combo_ollama_models.clear()
                self.combo_ollama_models.addItems(models)
                return
        except: pass
        try:
            r = requests.get(f"{url.rstrip('/')}/v1/models", timeout=1)
            if r.status_code == 200:
                models = [m['id'] for m in r.json().get('data', [])]
                self.combo_ollama_models.clear()
                self.combo_ollama_models.addItems(models)
        except: pass

    def download_model(self):
        repo = self.line_repo_id.text().strip()
        if not repo:
            QMessageBox.warning(self, "Error", "Please enter a Repo ID")
            return
        local_name = repo.replace("/", "_")
        local_path = self.models_dir / local_name
        if local_path.exists():
            QMessageBox.warning(self, "Warning", f"Folder {local_name} already exists.")
        self.lbl_dl_status.setText(f"Downloading {repo}...")
        self.dl_worker = DownloadWorker(repo, local_path)
        self.dl_worker.finished_signal.connect(self.on_dl_finished)
        self.dl_worker.error_signal.connect(self.on_dl_error)
        self.dl_worker.start()
        
    def on_dl_finished(self, path):
        self.lbl_dl_status.setText("Download Complete!")
        QMessageBox.information(self, "Success", f"Model downloaded to {path}")
        self.refresh_local_models()
        self.tabs_main.setCurrentIndex(2) # Switch to Model Manager (Index 2)
        
    def on_dl_error(self, err):
        self.lbl_dl_status.setText("Download Failed.")
        QMessageBox.critical(self, "Error", f"Download failed: {err}")

    def delete_model(self):
        item = self.list_models.currentItem()
        if not item: return
        name = item.text()
        p = self.models_dir / name
        ret = QMessageBox.question(self, "Confirm", f"Delete {name}?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if ret == QMessageBox.StandardButton.Yes:
            try:
                import shutil
                shutil.rmtree(p)
                self.refresh_local_models()
                QMessageBox.information(self, "Deleted", f"Deleted {name}")
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

    def check_custom_lang(self):
        if "Other" in self.combo_lang.currentText():
            self.line_custom_code.setVisible(True)
        else:
            self.line_custom_code.setVisible(False)
            
    def change_engine_ui(self):
        self.stack_config.setCurrentIndex(self.combo_engine.currentIndex())

    def log(self, msg: str, replace: bool = False):
        if replace:
            # Overwrite last line logic for progress (Not perfect in QTextEdit but allows dynamic updates)
            # A simpler approach for "Translating..." is to append it or update the last block.
            # However, for smoothness, we'll just check if the last line is a "Translating:" line and remove it.
            cursor = self.text_log.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            cursor.select(QTextCursor.SelectionType.BlockUnderCursor)
            text = cursor.selectedText()
            if "Translating:" in text or "LLM Processing:" in text:
                cursor.removeSelectedText()
                cursor.deletePreviousChar() # Delete newline too usually
            
            self.text_log.append(msg) # Appending without timestamp for progress
        else:
            self.text_log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def log_progress(self, msg: str):
        # Dedicated slot for progress updates to avoid cluttering the log with timestamps
        # We try to replace the last line if it matches our pattern
        cursor = self.text_log.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.select(QTextCursor.SelectionType.BlockUnderCursor)
        last_line = cursor.selectedText()
        
        # If last line was a progress line, replace it
        if "Translating:" in last_line or "LLM Processing:" in last_line:
            cursor.removeSelectedText()
            cursor.deletePreviousChar() 
        
        self.text_log.append(msg)
        # Scroll to bottom
        self.text_log.verticalScrollBar().setValue(self.text_log.verticalScrollBar().maximum())

    def start_process(self):
        # Auto-save before start (First Action)
        self.save_state(silent=True)
        
        # 1. Determine Files based on active SOURCE tab
        files = []
        # Support tabs are nested in Tab 0 (Source Selection)
        
        src_idx = self.tabs_source.currentIndex()
        if src_idx == 0: # Batch
            folder = self.line_folder.text()
            if not folder or not Path(folder).exists():
                 QMessageBox.warning(self, "Error", "Please select a valid folder.")
                 return
            pattern = "**/*.mkv" if self.chk_recursive.isChecked() else "*.mkv"
            files = sorted([str(p) for p in Path(folder).glob(pattern)])
            if not files:
                QMessageBox.warning(self, "Error", "No MKV files found.")
                return
        else: # Single
            f = self.line_single_file.text()
            if not f or not Path(f).exists():
                QMessageBox.warning(self, "Error", "Please select a valid file.")
                return
            files = [f]

        # 2. Gather Settings
        settings = {}
        
        # Language
        lang_text = self.combo_lang.currentText()
        if "Other" in lang_text:
            code = self.line_custom_code.text().strip()
            if not code:
                QMessageBox.warning(self, "Error", "Please enter a custom language code.")
                return
            settings['target_code'] = code
            settings['target_lang'] = "Custom"
        else:
            code = lang_text.split("(")[-1].strip(")")
            settings['target_code'] = code
            settings['target_lang'] = lang_text.split("(")[0].strip()

        # Engine
        idx = self.combo_engine.currentIndex()
        if idx == 0:
            settings['engine'] = 'local'
            path = self.line_model_path.text()
            if not path or not Path(path).exists():
                QMessageBox.warning(self, "Error", "Invalid local model path.")
                return
            settings['model_path'] = path
        else:
            settings['engine'] = 'llm'
            settings['api_base'] = self.line_api.text()
            settings['model_name'] = self.combo_ollama_models.currentText().strip() or "gemma2"
        
        # Advanced
        settings['batch_size'] = self.spin_batch.value()
        settings['pref_lang'] = self.line_pref_lang.text().strip()
        settings['output_mode'] = self.combo_output.currentText()
        settings['force_fmt'] = self.combo_fmt.currentText()
        settings['cleanup'] = self.chk_cleanup.isChecked()
        settings['remove_sdh'] = self.chk_sdh.isChecked()
        settings['sync_offset'] = self.spin_sync.value() # ms

        # Start
        self.btn_start.setEnabled(False)
        self.worker = TranslationWorker(settings, files)
        self.worker.log_signal.connect(self.log)
        self.worker.progress_text_signal.connect(self.log_progress)
        self.worker.finished_signal.connect(self.process_finished)
        self.worker.error_signal.connect(self.process_error)
        self.worker.start()

    def load_settings(self):
        self.saved_state = {}
        if self.settings_file.exists():
            try:
                text = self.settings_file.read_text(encoding='utf-8')
                self.saved_state = json.loads(text)
            except: pass # Ignore corrupted config

    def save_state(self, silent=True):
        state = {
            'language': self.combo_lang.currentText(),
            'custom_code': self.line_custom_code.text(),
            'engine_idx': self.combo_engine.currentIndex(),
            'model_path': self.line_model_path.text(),
            'api_url': self.line_api.text(),
            'ollama_model': self.combo_ollama_models.currentText(),
            'output_mode': self.combo_output.currentText(),
            'force_fmt': self.combo_fmt.currentText(),
            'cleanup': self.chk_cleanup.isChecked(),
            'remove_sdh': self.chk_sdh.isChecked(),
            'batch_size': self.spin_batch.value(),
            'sync_offset': self.spin_sync.value(),
            'pref_lang': self.line_pref_lang.text()
        }
        try:
            self.settings_file.write_text(json.dumps(state, indent=4), encoding='utf-8')
            if not silent:
                QMessageBox.information(self, "Settings Saved", "Configuration has been saved.")
        except Exception as e:
            if not silent:
                QMessageBox.critical(self, "Error", f"Failed to save settings: {e}")

    def toggle_theme(self):
        # Check current background color to determine state
        current_style = self.styleSheet()
        if "background-color: #2b2b2b" in current_style:
            # Switch to Light
            self.setStyleSheet("""
                QMainWindow { background-color: #f0f0f0; color: #000000; }
                QTabWidget::pane { border: 1px solid #ccc; }
                QTabBar::tab { background: #e0e0e0; color: #333; padding: 8px 15px; }
                QTabBar::tab:selected { background: #fff; color: #000; font-weight: bold; }
                QGroupBox { border: 1px solid #aaa; border-radius: 5px; margin-top: 10px; font-weight: bold; color: #007ACC; }
                QLineEdit, QComboBox, QSpinBox { padding: 5px; background: #fff; color: #000; border: 1px solid #ccc; }
                QTextEdit { background: #fff; color: #000; border: 1px solid #ccc; }
                QPushButton { padding: 6px; background: #007ACC; color: white; border: none; }
                QListWidget { background: #fff; color: #000; border: 1px solid #ccc; }
            """)
        else:
            # Switch to Dark (Default)
            self.apply_theme()

    def process_finished(self):
        self.btn_start.setEnabled(True)
        QMessageBox.information(self, "Done", "Processing Completed!")

    def process_error(self, msg):
        self.log(f"ERROR: {msg}")
        self.btn_start.setEnabled(True)
        QMessageBox.critical(self, "Error", msg)

def main():
    if not HAVE_PYQT:
        print("Error: PyQt6 is not installed. Please run: pip install PyQt6")
        sys.exit(1)
        
    app = QApplication(sys.argv)
    window = MKVMainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
