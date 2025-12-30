# MKV Subtitle Translator

A powerful, aesthetic, and fully local tool for extracting and translating subtitles from MKV files. Supports both offline neural models (MarianMT) and LLM-based translation (Ollama/OpenAI), preserving all original formatting and styles.

![Main UI](screenshot_main.png)

## ✨ Features

- **Automated Workflow**: Extracts subtitles from MKV videos, translates them, and optionally merges them back.
- **Dual Interface**:
    - **Desktop App (`main.py`)**: A rich PyQt6 application with themes (Light/Dark).
    - **Web Dashboard (`server.py`)**: A modern Gradio interface, perfect for Docker usage.
- **Neural Engines**:
    - **Offline**: Uses fast MarianMT models (e.g., `nllb-200`, `opus-mt`).
    - **LLM**: Connects to Ollama or OpenAI for context-aware, high-quality translation.
- **Real-Time Telemetry**: Watch the translation progress line-by-line in real-time.
- **Smart Output**:
    - Uploaded files are processed and saved to a dedicated `outputs/` folder.
    - Batch folder scans save results next to original files.
- **Format Preservation**: Retains ASS/SRT formatting, styling, and timing.

## 🚀 Installation

### Option A: Docker (Recommended)

Deeply integrated Docker support allows you to run the **Web Dashboard** instantly without manual dependency management.

1.  **Run with Compose**:
    ```bash
    docker-compose up --build
    ```
2.  **Access the Dashboard**:
    Open [http://localhost:8001](http://localhost:8001) in your browser.
    
    *(Note: Place your video files in the project folder to access them via "Batch Folder" mode inside Docker, or simply use "Single File" upload.)*

### Option B: Local Python Setup

1.  **System Requirements**:
    - Python 3.10+
    - FFmpeg installed (`sudo apt install ffmpeg` or download for Windows).

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *(For Web UI only, you can use `pip install -r requirements_docker.txt` to avoid PyQt6)*

3.  **Run the App**:
    - **Desktop Version**:
        ```bash
        python3 main.py
        ```
    - **Web Version**:
        ```bash
        python3 server.py
        ```

## 📂 Project Structure

- `mkv_core/`: Core logic package (Processing, translation engines, utils).
- `models/`: Directory where offline models are downloaded.
- `outputs/`: Default destination for processed files (Single File Mode).
- `main.py`: Desktop Application entry point.
- `server.py`: Web Server entry point.
- `config.json`: Persistent settings.

## 🖼️ Gallery

### Web Dashboard (Server)
![Server UI](screenshot_server.png)

## 📜 License

MIT License. Free to use and modify.
