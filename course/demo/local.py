"""Start the read-only local demo, optionally with its own loopback llama-server."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

from server import create_server

ROOT = Path(__file__).resolve().parents[3]


def wait_model(process, port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError("llama-server exited. Check the model log.")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if json.load(r)["status"] == "ok":
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server is not ready")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Start a private Qwen process")
    parser.add_argument("--stop", action="store_true", help="Stop a local demo on this port")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "RAGAssets")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model-port", type=int, default=18080)
    args = parser.parse_args()
    assets = args.assets_dir.resolve()
    marker = assets / "runtime" / f"local-demo-{args.port}.running"
    if args.stop:
        if marker.is_file():
            marker.unlink()
            print("Requested local demo shutdown.")
        else:
            print("No local demo marker on this port.")
        return
    process = server = None
    try:
        if args.live:
            exe = assets / "runtime/llama-server/llama-server.exe"
            model = assets / "models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf"
            if not exe.is_file() or not model.is_file():
                parser.error("Missing llama-server or Qwen GGUF. See course/DEPLOY.md")
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", args.model_port))
            log = assets / "runtime/logs/demo-model.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("ab") as output:
                process = subprocess.Popen([
                    str(exe), "-m", str(model), "-c", "4096", "-ngl", "99",
                    "-t", "4", "--parallel", "1", "--alias", "qwen2.5-3b",
                    "--host", "127.0.0.1", "--port", str(args.model_port)
                ], stdout=output, stderr=subprocess.STDOUT, cwd=exe.parent,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            wait_model(process, args.model_port)
        server = create_server(host="127.0.0.1", port=args.port, assets_dir=assets,
                               force_demo=not args.live, max_concurrent=1,
                               llm_url=f"http://127.0.0.1:{args.model_port}/v1/chat/completions")
        status = server.app_state.qa_engine.status()
        if args.live and (status["mode"] != "live" or not status["llm_reachable"]):
            raise RuntimeError("Real retrieval unavailable. Check E5, Python packages and knowledge files.")
        print(status["mode_label"], f"http://127.0.0.1:{server.server_port}", flush=True)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        server.timeout = 1
        try:
            while marker.exists():
                server.handle_request()
        finally:
            marker.unlink(missing_ok=True)
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.server_close()
        if process and process.poll() is None:
            process.terminate()
            process.wait(timeout=30)


if __name__ == "__main__":
    main()
