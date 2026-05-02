import os
import subprocess
import time
import urllib.request
from typing import Optional

class ServerManager:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ServerManager, cls).__new__(cls)
            cls._instance.process: Optional[subprocess.Popen] = None
        return cls._instance

    def get_server_executable(self) -> str:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        exe_path = os.path.join(base_dir, "llama_cpp", "llama-server.exe")
        if not os.path.exists(exe_path):
            raise FileNotFoundError(f"llama-server.exe not found at {exe_path}. Please run download_llama.py first.")
        return exe_path

    def start_server(self, model_path: str, n_ctx: int, port: int = 8080):
        # Stop existing server if running
        self.stop_server()
        
        exe_path = self.get_server_executable()
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
            
        print(f"Starting llama-server.exe with model: {model_path} on port {port}")
        
        cmd = [
            exe_path,
            "-m", model_path,
            "-c", str(n_ctx),
            "--port", str(port),
            "-ngl", "99" # Max GPU layers
        ]
        
        # Start the process in the background
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
        )
        
        # Wait for the server to become responsive
        self._wait_for_server(port)
        print("llama-server is ready.")

    def _wait_for_server(self, port: int, timeout: int = 60):
        url = f"http://127.0.0.1:{port}/health"
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req) as response:
                    if response.status == 200:
                        return
            except Exception:
                pass
            time.sleep(1)
        
        self.stop_server()
        raise TimeoutError("Timed out waiting for llama-server to start.")

    def stop_server(self):
        if self.process is not None:
            print("Stopping llama-server...")
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
            except Exception as e:
                print(f"Error terminating process: {e}")
            finally:
                self.process = None
                print("Server stopped.")

# Create a global instance
server_manager = ServerManager()
