# OfflineLLM

A private, offline-first RAG (Retrieval-Augmented Generation) chatbot designed to run locally on your hardware. It uses the official `llama.cpp` standalone server backend for maximum performance and stability, avoiding fragile Python bindings and wheel builds.

## 🚀 Features
- **100% Offline**: No data leaves your machine. Your private documents stay private.
- **Dynamic Chunking**: Configurable chunk sizes and overlaps via LangChain's `RecursiveCharacterTextSplitter`.
- **In-Text Citations**: Automatically injects document filenames into the LLM's context window to guarantee precise in-text citations.
- **Standalone Backend**: Downloads and manages the `llama-server` subprocess dynamically, avoiding `llama-cpp-python` compatibility issues.

## 📥 Installation

1. Clone the repository.
2. Double-click `setup.bat`. This will:
   - Create a Python virtual environment.
   - Install all required Python dependencies (Streamlit, LangChain, ChromaDB, etc).
   - Automatically download the latest pre-compiled Windows CUDA 12 binary of `llama.cpp` to the `llama_cpp/` directory.

## 🚀 Quick Start

1. **Launch**: Double-click `run.bat` to open the Chatbot in your browser.
2. **Configure Paths**: In the sidebar, select the locations of your:
   - **GGUF Model**: Your main LLM (e.g. Gemma 3).
   - **Embedding Model**: Your local HuggingFace embedding model directory (e.g. BGE-M3).
   - **Data Directory**: The folder containing your private Markdown (`.md`) files.
3. **Configure RAG Pipeline**: Adjust `Chunk Size` and `Chunk Overlap` if desired.
4. **Ingest**: Click `Update Data Source`.
5. **Chat**: Ask questions! The LLM will automatically cite the filenames in its answers.

## 🛠️ Updating the Inference Engine

If a new model architecture is released (e.g., Llama 4, Gemma 4), you do **not** need to reinstall Python packages.
Simply re-run `setup.bat`. It will fetch the absolute latest version of the `llama.cpp` standalone executable, immediately enabling support for the newest models.

## 📂 Project Structure

- `assets/`: UI assets such as logos.
- `src/`: Main source code containing the Streamlit App, Config, RAG Engine, and Server Manager.
- `download_llama.py`: Script to fetch the latest `llama.cpp` binaries from GitHub.
- `setup.bat`: Full installation script.
- `run.bat`: Application launch script.

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page.