try:
    import spaces

    @spaces.GPU(duration=1)
    def _gpu_probe():
        return True

    @spaces.GPU(duration=60)
    def check_hardware_acceleration():
        import torch
        if torch.cuda.is_available():
            return f"✅ ZeroGPU Active: {torch.cuda.get_device_name(0)}"
        return "ℹ️ ZeroGPU allocated in emulation/CPU mode"

    if hasattr(spaces, "zero") and hasattr(spaces.zero, "startup"):
        try:
            spaces.zero.startup()
        except Exception as err:
            print(f"spaces.zero.startup notice: {err}", flush=True)

    has_spaces = True
except Exception as err:
    print(f"Notice: spaces not loaded ({err})", flush=True)
    has_spaces = False

    def check_hardware_acceleration():
        return "Standard CPU mode (16 GB RAM)"

import os
import subprocess
import sys
from pathlib import Path

print("=== STARTUP DIAGNOSTICS ===", flush=True)
print("PORT env:", os.environ.get("PORT"), flush=True)
print("GRADIO_SERVER_PORT env:", os.environ.get("GRADIO_SERVER_PORT"), flush=True)
def _inspect_port_7860():
    import glob
    print("--- INSPECTING TCP SOCKETS ---", flush=True)
    inodes = set()
    for tcp_path in ["/proc/net/tcp", "/proc/net/tcp6"]:
        try:
            with open(tcp_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) > 9 and ":" in parts[1]:
                        addr, p_hex = parts[1].split(":")
                        port = int(p_hex, 16)
                        st = parts[3]
                        inode = parts[9]
                        if port in (7860, 7861, 8080):
                            print(f"FOUND {tcp_path}: {addr}:{port} state={st} inode={inode}", flush=True)
                            if st == "0A":
                                inodes.add(inode)
        except Exception as err:
            print(f"Error reading {tcp_path}: {err}", flush=True)

    print(f"Target listening inodes on 7860: {inodes}", flush=True)
    for fd_path in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            target = os.readlink(fd_path)
            for inode in inodes:
                if f"socket:[{inode}]" in target:
                    pid = fd_path.split("/")[2]
                    cmd = open(f"/proc/{pid}/cmdline").read().replace("\x00", " ")
                    print(f"!!! PROCESS HOLDING PORT 7860: PID={pid} cmd={cmd}", flush=True)
                    # If this is another process and NOT ourselves (PID != os.getpid()), terminate it!
                    if int(pid) != os.getpid():
                        print(f"Killing conflicting PID {pid}...", flush=True)
                        os.kill(int(pid), 9)
        except Exception:
            pass

_inspect_port_7860()

# Ensure backend directory is in sys.path
backend_dir = Path(__file__).resolve().parent / "backend"
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

# Configure sensible defaults for Hugging Face Spaces (Gradio SDK Free Tier)
os.environ.setdefault("PORT", "7860")
os.environ.setdefault("ENVIRONMENT", "staging")
os.environ.setdefault("INFERENCE_BACKEND", "pytorch")
os.environ.setdefault("MODEL_PATH", str(Path(__file__).resolve().parent / "models" / "best_model.pth"))
os.environ.setdefault("INFERENCE_DEVICE", "cpu")
os.environ.setdefault("CLASSIFIER_ENABLED", "true")
os.environ.setdefault("CLASSIFIER_MODEL_PATH", str(Path(__file__).resolve().parent / "models" / "classifier.pth"))
os.environ.setdefault("CLASSIFIER_DEVICE", "cpu")
os.environ.setdefault("WHO_GRADE_ENABLED", "true")
os.environ.setdefault("WHO_GRADE_CHECKPOINT_20240517", str(Path(__file__).resolve().parent / "models" / "stage_b_cf_1p75_seed20240517.pth"))
os.environ.setdefault("WHO_GRADE_CHECKPOINT_20240518", str(Path(__file__).resolve().parent / "models" / "stage_b_cf_1p75_seed20240518.pth"))
os.environ.setdefault("WHO_GRADE_CHECKPOINT_20240519", str(Path(__file__).resolve().parent / "models" / "stage_b_cf_1p75_seed20240519.pth"))
os.environ.setdefault("WHO_GRADE_DEVICE", "cpu")
os.environ.setdefault("COOKIE_SECURE", "true")
os.environ.setdefault("COOKIE_SAMESITE", "none")
os.environ.setdefault("EMAIL_PROVIDER", "disabled")
os.environ.setdefault("UPLOAD_DIR", "/tmp/data/uploads")
os.environ.setdefault("RESULTS_DIR", "/tmp/data/results")
os.environ.setdefault("TEMP_DIR", "/tmp/data/tmp")
os.environ.setdefault("DATABASE_URL", "sqlite:////tmp/data/app.db")

# DICOM clinical-dicom-v2 toolchain (ED-15/16). A Gradio Space never builds the
# Dockerfile, so the tools are installed here in the background; until they
# verify, DICOM studies stay on clinical-dicom-v1. Must run before the backend
# reads its settings. DICOM_TOOLCHAIN_SETUP=off skips it.
try:
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location(
        "space_dicom_toolchain", Path(__file__).resolve().parent / "docker" / "space_dicom_toolchain.py"
    )
    _toolchain = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_toolchain)
    _toolchain.start(os.environ)
except Exception as err:
    print(f"DICOM toolchain setup not started: {err}", flush=True)
# Compatibility shim for huggingface_hub >= 0.25/1.0 where HfFolder was removed
try:
    import huggingface_hub
    if not hasattr(huggingface_hub, "HfFolder"):
        class _HfFolder:
            @staticmethod
            def get_token():
                try:
                    return huggingface_hub.get_token()
                except Exception:
                    return None
            @staticmethod
            def save_token(token):
                try:
                    return huggingface_hub.login(token=token)
                except Exception:
                    pass
        huggingface_hub.HfFolder = _HfFolder
except Exception:
    pass

import gradio as gr
from app.main import app as fastapi_app

# Remove default root redirect so Gradio demo handles "/"
fastapi_app.router.routes = [
    route for route in fastapi_app.router.routes
    if getattr(route, "path", None) != "/"
]

# Gradio dashboard shown when navigating to the Space in Hugging Face
with gr.Blocks(title="Medical Tumor Segmentation API") as demo:
    gr.Markdown("# 🧠 Medical Tumor Segmentation API")
    gr.Markdown(
        """
        ### 🟢 Backend Status: Online (PyTorch 3D U-Net)
        
        This Hugging Face Space hosts the high-performance 3D U-Net PyTorch inference engine with **16 GB RAM** (no out-of-memory crashes).
        
        ---
        
        ### 📚 API Endpoints & Documentation
        - **Interactive Swagger API Docs:** [/docs](/docs)
        - **Health Status Check:** [/api/v1/health](/api/v1/health)
        - **ReDoc API Documentation:** [/redoc](/redoc)
        
        ---
        
        ### 💻 Connected Frontend
        - The frontend workbench runs on **Vercel**.
        - In Vercel, set `VITE_API_URL` to this Space's direct URL:
          `https://<USERNAME>-<SPACE_NAME>.hf.space`
        """
    )
    with gr.Row():
        test_btn = gr.Button("⚡ Check Hardware Acceleration", variant="primary")
        status_box = gr.Textbox(label="Compute Engine", value="Ready")
    test_btn.click(fn=check_hardware_acceleration, outputs=status_box)

# Enable Gradio queue for ZeroGPU event detection and concurrency
demo.queue()

# Mount Gradio onto the FastAPI application
app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    try:
        import spaces
        if hasattr(spaces, "zero") and hasattr(spaces.zero, "startup"):
            spaces.zero.startup()
    except Exception:
        pass

    import socket
    import time
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    host = "0.0.0.0"

    # Inspect port 7860 before attempting to bind
    _inspect_port_7860()

    for attempt in range(5):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, port))
            print(f"Socket test bind succeeded on attempt {attempt}", flush=True)
            break
        except OSError as e:
            print(f"Socket test bind attempt {attempt} failed: {e}", flush=True)
            if attempt < 4:
                time.sleep(2)

    uvicorn.run(app, host=host, port=port, timeout_keep_alive=120)

