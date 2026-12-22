#!/usr/bin/python3 -I
# SPDX-License-Identifier: Apache-2.0
"""Run a loopback Qwen3-ASR server with an explicit SMT or GGUF audio encoder."""
import argparse
from contextlib import contextmanager, ExitStack
import errno
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.request import urlopen


BUNDLE = "qwen3-asr-0.6B-dynq-q40"
SHA256 = "70b4431e8985f4d9f7f543ace851eff381e0d130cdf09c3097858b38a2028fba"
ARCHIVE_BYTES = 608254983
GGUF_BUNDLE = "qwen3-asr-0.6B-gguf-q80-q40-mixed"
GGUF_SHA256 = "3237930c7353fa580a7b72f6edd0f20bfeca3a69616bfd86469ea4d1b9471be2"
GGUF_BYTES = 713172042
GGUF_TEXT = "Qwen3-ASR-0.6B-Q4_0-IMAT.gguf"
GGUF_AUDIO = "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"
BACKENDS = ("smt", "gguf")
HOST = "127.0.0.1"


def core_ids(profile):
    if not isinstance(profile, dict) or profile.get("model") != "qwen3-asr":
        raise ValueError("Expected model=qwen3-asr")
    if profile.get("backend", "smt") not in BACKENDS:
        raise ValueError("Expected backend=smt or gguf")
    unknown = profile.keys() - {"model", "a100_cores", "threads", "backend"}
    if unknown:
        raise ValueError(f"Unknown server settings: {sorted(unknown)}")
    cores = profile.get("a100_cores")
    if (not isinstance(cores, list) or not cores
            or any(type(c) is not int or not 0 <= c < 8 for c in cores)
            or len(set(cores)) != len(cores)):
        raise ValueError("a100_cores must contain distinct K3 A100 IDs in 0..7")
    threads = profile.get("threads", len(cores))
    if type(threads) is not int or threads != len(cores):
        raise ValueError("threads must match the number of a100_cores")
    return [str(8 + c) for c in cores]


def server_env(ids):
    env = os.environ.copy()
    # Old EP versions append the environment affinity to the session option.
    for key in ("SPACEMIT_EP_INTRA_THREAD_AFFINITY", "SPACEMIT_EP_INTRA_THREAD_NUM",
                "SPACEMIT_EP_INTER_THREAD_NUM", "NOTIFY_SOCKET"):
        env.pop(key, None)
    env.update(SPACEMIT_PERFER_CORE_ID=",".join(ids), GGML_SPACEMIT_WORKERS=str(len(ids)),
               GGML_SPACEMIT_BACKEND="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return env


def model_config(directory, ids, backend="smt"):
    """Build a private overlay, never rewrite a shared model cache."""
    if backend == "gguf":
        # This preset has no config.json. The encoder and decoder must be a matching pair.
        def weight(name, size):
            path = directory / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
                raise ValueError(f"Missing or invalid GGUF weight: {path}")
            with path.open("rb") as stream:
                if stream.read(4) != b"GGUF":
                    raise ValueError(f"Invalid GGUF header: {path}")
            return str(path.resolve())

        return {"text": weight(GGUF_TEXT, 469072608), "mmproj": weight(GGUF_AUDIO, 214392544)}
    if not (directory / "config.json").is_file():
        raise ValueError(f"Missing {directory}/config.json. Supply an SMT bundle or run --prepare.")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    architectures = config.get("architectures") if isinstance(config, dict) else None
    if (not isinstance(architectures, list) or not all(isinstance(name, str) for name in architectures)
            or "Qwen3ASRForConditionalGeneration" not in architectures):
        raise ValueError("Expected architectures to be a list containing Qwen3ASRForConditionalGeneration")
    audio = config["audio_model"]
    text = config["text_model"]
    if not isinstance(audio, dict) or not isinstance(text, dict) or not isinstance(audio.get("ep_config", {}), dict):
        raise ValueError("Invalid audio_model, text_model or ep_config")
    directory = directory.resolve()
    for section, key, suffix in ((audio, "frontend_model_path", ".onnx"),
                                 (audio, "backend_model_path", ".onnx"), (text, "model_path", ".gguf")):
        path = (directory / section[key]).resolve()
        if (directory not in path.parents or path.suffix != suffix
                or not path.is_file() or not path.stat().st_size):
            raise ValueError(f"Missing or invalid {key}: {path}")
        section[key] = str(path)
    audio.setdefault("ep_config", {}).update(
        SPACEMIT_EP_INTER_THREAD_NUM="1", SPACEMIT_EP_INTRA_THREAD_NUM=str(len(ids)),
        SPACEMIT_EP_INTRA_THREAD_AFFINITY=";".join(ids))
    return config


def download(directory, ids, backend="smt"):
    """Only one caller should fetch a missing bundle, regardless of its server port."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock file beside the cache so waiters always lock the same inode.
    with directory.with_name(f".{directory.name}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not directory.exists():
            _download_and_publish(directory, ids, backend)


def _download_and_publish(directory, ids, backend):
    """Stage the pinned default bundle next to the cache and publish only after validation."""
    name, length, expected = ((GGUF_BUNDLE, GGUF_BYTES, GGUF_SHA256) if backend == "gguf"
                              else (BUNDLE, ARCHIVE_BYTES, SHA256))
    url = f"https://archive.spacemit.com/spacemit-ai/model_zoo/asr/{name}.tar.gz"
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        archive = Path(tmp) / "model.tar.gz"
        digest = hashlib.sha256()
        size = 0
        with urlopen(url, timeout=60) as response, archive.open("xb") as output:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                size += len(block)
                if size > length:
                    raise ValueError("Oversized Qwen3-ASR archive")
                digest.update(block)
                output.write(block)
        if size != length or digest.hexdigest() != expected:
            raise ValueError("Qwen3-ASR archive size or SHA256 mismatch")
        staged = Path(tmp) / name
        staged.mkdir()
        with tarfile.open(archive, "r:gz") as bundle:
            for entry in bundle:
                if entry.isdir():
                    continue
                path = Path(entry.name)
                if not entry.isfile() or path.parent != Path(name) or path.name in (".", ".."):
                    raise ValueError(f"Invalid Qwen3-ASR archive member: {entry.name}")
                with bundle.extractfile(entry) as src, (staged / path.name).open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
        model_config(staged, ids, backend)
        staged.rename(directory)


def command(server, config, runtime, ids, port, backend="smt"):
    if backend == "gguf":
        model = ["-m", config["text"], "--mmproj", config["mmproj"], "--mmproj-device", "SPACEMIT0",
                 "--reasoning", "off"]
    else:
        (runtime / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        model = ["-m", config["text_model"]["model_path"], "--media-backend", "smt", "--smt-config-dir", str(runtime)]
    threads = str(len(ids))
    return [server, *model, "--device", "SPACEMIT0", "-ngl", "99",
            "-t", threads, "-tb", threads, "-c", "4096", "--parallel", "1", "--threads-http", "2",
            "--warmup", "--jinja", "--no-cache-prompt", "--flash-attn", "on", "--no-webui",
            "--host", HOST, "--port", str(port), "--alias", "qwen3-asr"]


def owns_listener(pid, port):
    """Check the actual TCP listener, including servers started outside our lock."""
    if sys.platform != "linux":
        result = subprocess.run(["lsof", "-nP", "-a", "-p", str(pid), f"-iTCP@{HOST}:{port}", "-sTCP:LISTEN"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        return result.returncode == 0

    # /proc/PID/net/tcp covers the whole network namespace. Match its LISTEN
    # inodes to the child's open descriptors, not just the address and port.
    proc = Path("/proc") / str(pid)
    address = f"{int.from_bytes(socket.inet_aton(HOST), sys.byteorder):08X}:{port:04X}"
    listeners = set()
    with (proc / "net/tcp").open() as table:
        for line in table:
            fields = line.split()
            if fields[1] == address and fields[3] == "0A":
                listeners.add(f"socket:[{fields[9]}]")
    if not listeners:
        return False
    for fd in (proc / "fd").iterdir():
        try:
            listeners.discard(os.readlink(fd))
        except FileNotFoundError:
            continue  # A transient file may close while enumerating descriptors.
        if not listeners:
            return True
    return False


def wait_ready(child, port, timeout=75):
    def check_owner():
        try:
            owned = owns_listener(child.pid, port)
        except OSError as exc:
            raise RuntimeError(f"Cannot verify the listener on {HOST}:{port}: {exc}") from exc
        if not owned:
            raise RuntimeError(f"llama-server does not own {HOST}:{port}")

    deadline = time.monotonic() + timeout
    while child.poll() is None:
        if time.monotonic() >= deadline:
            raise TimeoutError("Qwen3-ASR did not become ready")
        conn = http.client.HTTPConnection(HOST, port, timeout=1)
        try:
            conn.connect()
            check_owner()
            conn.request("GET", "/health")
            response = conn.getresponse()
            payload = json.loads(response.read(4096)) if response.status == 200 else None
            if isinstance(payload, dict) and payload.get("status") == "ok":
                check_owner()
                if child.poll() is None:
                    return
        except (OSError, http.client.HTTPException, ValueError):
            pass
        finally:
            conn.close()
        time.sleep(0.2)
    raise RuntimeError(f"llama-server exited during startup ({child.returncode})")


@contextmanager
def claim_endpoint(port):
    """Serialize launchers from the first port probe through child shutdown."""
    if sys.platform == "linux":
        # Abstract sockets share the TCP network namespace, even across systemd PrivateTmp.
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as guard:
            try:
                guard.bind(f"\0spacemit-asr-qwen3:{HOST}:{port}")
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                raise OSError(errno.EADDRINUSE, f"Qwen3-ASR already starting or running on {HOST}:{port}") from exc
            yield
    else:
        # Other Unix hosts have no abstract sockets. Keep one per-user lock file.
        cache = Path.home() / ".cache" / "spacemit_asr"
        cache.mkdir(parents=True, exist_ok=True)
        with (cache / "launcher.lock").open("a") as guard:
            fcntl.lockf(guard, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, port)
            yield


def serve(args, env, port):
    with claim_endpoint(port):
        # Also reject listeners that were started outside this launcher.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((HOST, port))
        run_child(args, env, port)


def run_child(args, env, port):
    child = None
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        if stopping:
            return
        stopping = True
        # Never interrupt Popen before we have the handle needed for cleanup.
        if child is not None:
            raise SystemExit(0)

    with ExitStack() as handlers:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous = signal.signal(sig, stop)
            handlers.callback(signal.signal, sig, previous)
        try:
            if stopping:
                return
            child = subprocess.Popen(args, env=env)
            if stopping:
                return
            wait_ready(child, port)
            address = os.environ.get("NOTIFY_SOCKET")
            if address:
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify:
                    notify.sendto(b"READY=1", "\0" + address[1:] if address.startswith("@") else address)
            print(f"Qwen3-ASR ready at http://{HOST}:{port}/v1/chat/completions", flush=True)
            raise RuntimeError(f"llama-server exited unexpectedly ({child.wait()})")
        finally:
            stopping = True
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def check_runtime(env, backend):
    """Probe the installed server before changing a device profile or fetching weights."""
    server = shutil.which("llama-server")
    if not server:
        raise ValueError("Install llama.cpp-tools-spacemit or use an external endpoint")

    def probe(option):
        return subprocess.run([server, option], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=15, check=True, text=True).stdout

    flags = set(probe("--help").replace(",", " ").split())
    if backend == "gguf":
        if not {"--mmproj", "--mmproj-device", "--reasoning"} <= flags:
            raise ValueError("This llama-server lacks the required GGUF audio options. "
                             "Select a compatible binary or use an external endpoint.")
        # The original 0.2.5 advertises --mmproj but expects an unfused ffn_gate tensor.
        # Probe the selected binary: a different package may be installed system-wide.
        if "--version" in flags and "commit 98fa194d2" in probe("--version"):
            raise ValueError("This llama-server build cannot load the Qwen3-ASR dual GGUF preset. "
                             "Use --backend smt with the original 0.2.5 or install a compatible GGUF build.")
    elif not {"--media-backend", "--smt-config-dir"} <= flags:
        raise ValueError("This llama-server lacks the SMT audio backend. "
                         "Try --backend gguf for a supported projector build, or use an external endpoint.")
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    placement = parser.add_mutually_exclusive_group(required=True)
    placement.add_argument("--config", type=Path, help="JSON with model=qwen3-asr and a100_cores")
    placement.add_argument("--a100-cores", help="Comma-separated logical A100 IDs, e.g. 4,5")
    parser.add_argument("--backend", choices=BACKENDS, help="Audio backend with --a100-cores (default: smt)")
    parser.add_argument("--model-dir", type=Path, help="Existing model bundle for the selected backend")
    parser.add_argument("--port", type=int, default=8063)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-runtime", action="store_true", help="Check server compatibility without model files")
    mode.add_argument("--prepare", action="store_true", help="Fetch the default model if missing, check and exit")
    mode.add_argument("--check", action="store_true", help="Check the server and local files without downloading")
    opts = parser.parse_args()
    try:
        if not 1 <= opts.port <= 65535:
            raise ValueError("Invalid port")
        if opts.config:
            if opts.backend:
                raise ValueError("Set backend in the JSON profile when using --config")
            profile = json.loads(opts.config.read_text(encoding="utf-8"))
        else:
            profile = {"model": "qwen3-asr", "backend": opts.backend or "smt",
                       "a100_cores": [int(s) for s in opts.a100_cores.split(",")]}
        ids = core_ids(profile)
        backend = profile.get("backend", "smt")
        env = server_env(ids)
        server = check_runtime(env, backend)
        if opts.check_runtime:
            print(f"Verified {backend} server options: {server}")
            return
        bundle = GGUF_BUNDLE if backend == "gguf" else BUNDLE
        directory = opts.model_dir or Path.home() / ".cache/models/asr" / bundle
        if opts.prepare and not opts.model_dir and not directory.exists():
            download(directory, ids, backend)
        config = model_config(directory, ids, backend)
        if opts.check or opts.prepare:
            print(f"Verified Qwen3-ASR files in {directory}, CPUs {','.join(ids)}")
            return
        with tempfile.TemporaryDirectory(prefix="qwen3-asr-") as tmp:
            serve(command(server, config, Path(tmp), ids, opts.port, backend), env, opts.port)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError,
            subprocess.SubprocessError, tarfile.TarError) as exc:
        sys.exit(f"spacemit-asr-qwen3: {exc}")


if __name__ == "__main__":
    main()
