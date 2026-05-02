import os
import json
from dataclasses import dataclass, asdict

@dataclass
class AppConfig:
    # Paths
    base_dir: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_directory: str = os.path.join(base_dir, "data")
    
    # Model Paths (Adjusted based on existing file structure)
    # The embedding model is in models/bge-m3/
    embedding_model_path: str = os.path.join(base_dir, "models", "bge-m3") 
    
    # The GGUF model is inside the 'models' directory
    model_path: str = os.path.join(base_dir, "models", "google_gemma-3-4b-it-Q4_K_M.gguf")
    
    # Vector Store
    persist_directory: str = os.path.join(base_dir, "chroma_db")
    
    # Hardware / Inference
    n_gpu_layers: int = -1  # Offload all to GPU
    embedding_device: str = "cuda"
    n_ctx: int = 64000
    
    # Generation / RAG Settings
    max_tokens: int = 1024
    system_prompt: str = "You are a helpful AI assistant running completely offline to preserve privacy. Answer the user's question based on the provided context and your knowledge. Cite your sources in the text using the Document Title, for example: [filename.md]."
    max_sources: int = 20
    chunk_size: int = 1000
    chunk_overlap: int = 200

    def __post_init__(self):
        self.load_config()

    def load_config(self):
        config_path = os.path.join(self.base_dir, "config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for key, value in data.items():
                        if hasattr(self, key):
                            setattr(self, key, value)
            except Exception as e:
                print(f"Error loading config: {e}")

    def save_config(self):
        config_path = os.path.join(self.base_dir, "config.json")
        data = asdict(self)
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            print(f"Error saving config: {e}")
