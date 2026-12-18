# anonymous download of the public Qwen3-VL weights (no token)
import sys; from huggingface_hub import snapshot_download
for r in sys.argv[1:]: print(r, snapshot_download(r, token=False, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]), flush=True)
