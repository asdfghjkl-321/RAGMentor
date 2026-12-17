import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--component", choices=("all", "model", "app", "collector", "server"), default="all")
    parser.add_argument("--device", default="Vulkan0", help="llama-server device from --list-devices")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent.parent
    assets = (args.assets_dir or project.parent / "RAGAssets").resolve()
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    subprocess.run(
        [sys.executable, str(project / "course" / "bootstrap.py"), "--assets-dir", str(assets)],
        check=True, creationflags=flags,
    )
    env = os.environ.copy()
    for line in (assets / "runtime" / "app.env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip("\"").strip("'")
    env["NODE_USE_ENV_PROXY"] = "1"
    services = []
    if args.component in ("all", "model"):
        executable = assets / "runtime" / "llama-server" / "llama-server.exe"
        model = assets / "models" / "gguf" / "qwen2.5-3b-instruct-q4_k_m.gguf"
        if not executable.is_file() or not model.is_file():
            raise RuntimeError("Model runtime or verified weights are missing")
        services.append(("model", 8080, executable.parent, [
            str(executable), "-m", str(model), "-c", "4096", "-ngl", "99",
            "--device", args.device, "-t", "4", "--parallel", "1",
            "--alias", "qwen2.5-3b", "--host", "127.0.0.1", "--port", "8080",
        ]))
    if args.component in ("all", "app", "server"):
        if not (project / "server" / "node_modules" / ".prisma" / "client" / "index.js").is_file():
            raise RuntimeError("Generate the Prisma client and migrate the private project database first")
        if not all((project / "server" / "public" / name).is_file() for name in ("index.js", "index.css")):
            raise RuntimeError("Build the frontend into server/public first")
    if args.component in ("all", "app", "collector"):
        services.append(("collector", 8888, project / "collector", ["node", "index.js"]))
    if args.component in ("all", "app", "server"):
        services.append(("server", 3001, project / "server", ["node", "index.js"]))
    for name, port, directory, command in services:
        with socket.socket() as connection:
            connection.settimeout(1)
            if connection.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError("Port {} is already in use; no existing process was stopped".format(port))
    pid_file = assets / "runtime" / "pids.json"
    pids = json.loads(pid_file.read_text(encoding="utf-8")) if pid_file.exists() else {}
    for name, port, directory, command in services:
        with (assets / "runtime" / "logs" / (name + ".log")).open("ab") as log:
            process = subprocess.Popen(
                command, cwd=str(directory), env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=flags,
            )
        pids[name] = {"pid": process.pid, "port": port, "command": command}
        print("Started {} process {}; readiness still needs verification".format(name, process.pid))
    pid_file.write_text(json.dumps(pids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
