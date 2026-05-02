import urllib.request
import json
import zipfile
import os

def download_latest_llama():
    url = "https://api.github.com/repos/ggerganov/llama.cpp/releases/latest"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    print("Fetching latest release info...")
    try:
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
    except Exception as e:
        print(f"Failed to fetch release info: {e}")
        return

    assets = data.get('assets', [])
    target_asset = None
    for asset in assets:
        # Try to find CUDA 12 explicitly, fall back to any CUDA version if 12 isn't found
        if "-bin-win-cuda-12" in asset['name'] and "cudart" not in asset['name']:
            target_asset = asset
            break

    if target_asset:
        download_url = target_asset['browser_download_url']
        print(f"Downloading {target_asset['name']}...")
        urllib.request.urlretrieve(download_url, "llama.zip")
        print("Extracting...")
        with zipfile.ZipFile("llama.zip", 'r') as zip_ref:
            zip_ref.extractall("llama_cpp")
        os.remove("llama.zip")
        print("Successfully downloaded and extracted to llama_cpp folder.")
    else:
        print("Could not find the CUDA Windows release in the latest assets.")

if __name__ == "__main__":
    download_latest_llama()