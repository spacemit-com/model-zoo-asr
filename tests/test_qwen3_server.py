# SPDX-License-Identifier: Apache-2.0
"""Qwen3-ASR launch contract. No native module, hardware, service or network download required."""
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import multiprocessing
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "python/spacemit_asr/qwen3_server.py"
SPEC = importlib.util.spec_from_file_location("qwen3_server", SCRIPT)
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)


def prepare_after_cache_miss(directory, archive, start):
    def fetch(*args, **kwargs):
        # A second fetch fails even if the processes happen to run sequentially.
        (directory.parent / "fetched").touch(exist_ok=False)
        return io.BytesIO(archive)

    server.ARCHIVE_BYTES = len(archive)
    server.SHA256 = hashlib.sha256(archive).hexdigest()
    server.urlopen = fetch
    start.wait(timeout=5)
    server.download(directory, ["12"])
    server.model_config(directory, ["12"])


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        home = mock.patch.dict(os.environ, HOME=str(self.root))
        home.start()
        self.addCleanup(home.stop)
        self.model = self.root / "bundle"
        self.model.mkdir()
        self.config = {
            "architectures": ["Qwen3ASRForConditionalGeneration"],
            "audio_model": {"frontend_model_path": "front.onnx", "backend_model_path": "back.onnx",
                            "ep_config": {"other": "keep", "SPACEMIT_EP_INTRA_THREAD_NUM": "8"}},
            "text_model": {"model_path": "text.gguf"},
        }
        (self.model / "config.json").write_text(json.dumps(self.config))
        for name in ("front.onnx", "back.onnx", "text.gguf"):
            (self.model / name).write_bytes(b"dummy")
        self.profile = {"model": "qwen3-asr", "a100_cores": [4, 5], "threads": 2}

    def test_validate_profile_and_order(self):
        self.assertEqual(server.core_ids(self.profile), ["12", "13"])
        self.assertEqual(server.core_ids(dict(self.profile, a100_cores=[7, 0])), ["15", "8"])
        for cores in ([0, 0], [], [3, 8], [-1, 2], [True, 3], [0.0, 1], "4,5", [0]):
            with self.subTest(cores=cores), self.assertRaises(ValueError):
                server.core_ids(dict(self.profile, a100_cores=cores))
        for kwargs in ({"threads": 2.0}, {"model": "sensevoice"}, {"endpoint": "http://outside"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                server.core_ids(dict(self.profile, **kwargs))

    def test_encoder_and_decoder_get_same_cores_without_changing_cache(self):
        ids = server.core_ids(self.profile)
        cfg = server.model_config(self.model, ids)
        args = server.command("llama-server", cfg, self.root, ids, 8070)
        generated = json.loads((self.root / "config.json").read_text())
        ep = generated["audio_model"]["ep_config"]
        self.assertEqual(ep, {"other": "keep", "SPACEMIT_EP_INTRA_THREAD_NUM": "2",
                              "SPACEMIT_EP_INTRA_THREAD_AFFINITY": "12;13", "SPACEMIT_EP_INTER_THREAD_NUM": "1"})
        self.assertEqual(json.loads((self.model / "config.json").read_text()), self.config)
        for flag, value in {"-m": str((self.model / "text.gguf").resolve()), "--media-backend": "smt",
                            "--smt-config-dir": str(self.root), "-t": "2", "-tb": "2",
                            "--host": "127.0.0.1", "--port": "8070", "--alias": "qwen3-asr"}.items():
            self.assertEqual(args[args.index(flag) + 1], value)
        with mock.patch.dict(os.environ, SPACEMIT_EP_INTRA_THREAD_AFFINITY="8;9", NOTIFY_SOCKET="external"):
            env = server.server_env(ids)
            self.assertNotIn("SPACEMIT_EP_INTRA_THREAD_AFFINITY", env)
            self.assertNotIn("NOTIFY_SOCKET", env)
            self.assertEqual(os.environ["SPACEMIT_EP_INTRA_THREAD_AFFINITY"], "8;9")
            self.assertEqual(env["SPACEMIT_PERFER_CORE_ID"], "12,13")
            self.assertEqual(env["GGML_SPACEMIT_WORKERS"], "2")

    def test_model_cannot_reference_a_missing_file_or_escape_bundle(self):
        path = self.model / "front.onnx"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "frontend_model_path"):
            server.model_config(self.model, ["12"])
        outside = self.root / "outside.onnx"
        outside.write_bytes(b"dummy")
        path.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "frontend_model_path"):
            server.model_config(self.model, ["12"])

    def test_model_requires_an_exact_architecture_in_a_list(self):
        name = "Qwen3ASRForConditionalGeneration"
        for value in (None, [], name, "Other" + name, {name: True}, ["Other" + name], [name, 1]):
            with self.subTest(architectures=value), self.assertRaisesRegex(ValueError, "architectures"):
                (self.model / "config.json").write_text(json.dumps(dict(self.config, architectures=value)))
                server.model_config(self.model, ["12"])

    def model_archive(self):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as bundle:
            bundle.add(self.model, arcname=server.BUNDLE)
        return data.getvalue()

    def test_two_cache_misses_share_one_download(self):
        target = self.root / ".cache/models/asr" / server.BUNDLE
        ctx = multiprocessing.get_context("spawn")
        args = (target, self.model_archive(), ctx.Barrier(2))
        workers = [ctx.Process(target=prepare_after_cache_miss, args=args) for _ in range(2)]
        try:
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=8)
                self.assertEqual(worker.exitcode, 0)
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
        self.assertTrue((target.parent / "fetched").exists())
        self.assertEqual((target / "text.gguf").read_bytes(), b"dummy")

    def test_prepare_publishes_only_a_verified_model_and_reuses_it_offline(self):
        archive = self.model_archive()
        target = self.root / ".cache/models/asr" / server.BUNDLE
        with mock.patch.object(server, "ARCHIVE_BYTES", len(archive)), \
                mock.patch.object(server, "SHA256", hashlib.sha256(archive).hexdigest()), \
                mock.patch.object(server, "urlopen", side_effect=[io.BytesIO(b"bad"), io.BytesIO(archive)]) as fetch, \
                mock.patch.object(server.shutil, "which", return_value="/bin/llama-server"), \
                mock.patch.object(server.subprocess, "run") as check, mock.patch.object(server, "serve") as serve, \
                mock.patch.object(Path, "home", return_value=self.root), \
                mock.patch.object(sys, "argv", ["asr", "--a100-cores", "4,5", "--prepare"]):
            check.return_value.stdout = "--mmproj"
            with self.assertRaisesRegex(SystemExit, "lacks the SMT"):
                server.main()
            fetch.assert_not_called()
            check.return_value.stdout = "--media-backend --smt-config-dir"
            with self.assertRaisesRegex(SystemExit, "SHA256"):
                server.main()
            self.assertFalse(target.exists())
            server.main()
            self.assertTrue((target / "text.gguf").is_file())
            server.main()
            self.assertEqual(fetch.call_count, 2)
            serve.assert_not_called()

    def test_port_conflict_does_not_launch_or_adopt_existing_server(self):
        with socket.socket() as existing, mock.patch.object(server.subprocess, "Popen") as launch:
            existing.bind((server.HOST, 0))
            existing.listen()
            with self.assertRaises(OSError):
                server.serve([], {}, existing.getsockname()[1])
            launch.assert_not_called()

    @contextmanager
    def loading_launcher(self):
        # Hold the first child between the port probe and listen(), without timing sleeps.
        child = """
import http.server, socket, sys
class Health(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
    s.sendto(b'loading', sys.argv[1])
if sys.stdin.read(1):
    http.server.HTTPServer(('127.0.0.1', int(sys.argv[2])), Health).serve_forever()
"""
        launcher = """
import os, runpy, sys
server = runpy.run_path(sys.argv[1])
cmd = [sys.executable, '-B', '-c', sys.argv[2], os.environ['NOTIFY_SOCKET'], sys.argv[3]]
server['serve'](cmd, server['server_env'](['12', '13']), int(sys.argv[3]))
"""
        with socket.socket() as probe:
            probe.bind((server.HOST, 0))
            port = probe.getsockname()[1]
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as notify:
            address = str(self.root / "notify")
            notify.bind(address)
            notify.settimeout(5)
            env = dict(os.environ, NOTIFY_SOCKET=address, TMPDIR=str(self.root))
            args = [sys.executable, "-B", "-c", launcher, str(SCRIPT), child, str(port)]
            with subprocess.Popen(args, env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL) as first:
                try:
                    self.assertEqual(notify.recv(64), b"loading")
                    yield first, notify, port
                finally:
                    first.terminate()
                    first.wait(timeout=8)

    def test_concurrent_launchers_cannot_share_readiness(self):
        with self.loading_launcher() as (first, notify, port):
            with mock.patch.object(server.subprocess, "Popen", side_effect=AssertionError("duplicate child")):
                with self.assertRaises(OSError):
                    server.serve([], {}, port)
            first.stdin.write(b"1")
            first.stdin.flush()
            self.assertEqual(notify.recv(64), b"READY=1")
            with self.assertRaises(OSError), server.claim_endpoint(port):
                self.fail("claim released before child exit")
        with server.claim_endpoint(port):
            self.assertEqual(first.returncode, 0)

    def test_external_listener_cannot_report_ready_for_a_loading_child(self):
        with self.loading_launcher() as (first, notify, port), socket.socket() as other:
            other.bind((server.HOST, port))
            other.listen()
            other.settimeout(5)
            with other.accept()[0] as conn:
                conn.settimeout(5)
                if conn.recv(4096):
                    conn.sendall(b'HTTP/1.0 200 OK\r\n\r\n{"status":"ok"}')
            self.assertNotEqual(first.wait(timeout=5), 0)
            notify.setblocking(False)
            with self.assertRaises(BlockingIOError):
                notify.recv(64)

    def test_stop_during_spawn_reaps_child_before_returning(self):
        def unprotected(*args):
            self.fail("stop handler was not registered before Popen")

        previous = signal.signal(signal.SIGTERM, unprotected)
        self.addCleanup(signal.signal, signal.SIGTERM, previous)
        with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE) as child:
            def spawn(*args, **kwargs):
                signal.raise_signal(signal.SIGTERM)
                return child

            with mock.patch.object(server.subprocess, "Popen", side_effect=spawn), \
                    mock.patch.object(server, "wait_ready", side_effect=AssertionError("startup continued")):
                server.run_child([], {}, 8063)
            self.assertIsNotNone(child.poll())
            self.assertIs(signal.getsignal(signal.SIGTERM), unprotected)

    @unittest.skipIf(sys.version_info < (3, 11), "Requires the standard TOML reader")
    def test_wheel_launcher_declaration(self):
        import tomllib
        project = tomllib.loads((SCRIPT.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertIn("setuptools>=61.0.0", project["build-system"]["requires"])
        self.assertEqual(project["project"]["scripts"]["spacemit-asr-qwen3"], "spacemit_asr.qwen3_server:main")

    def test_early_exit_and_timeout_are_not_ready(self):
        with self.assertRaisesRegex(RuntimeError, "exited"):
            server.wait_ready(mock.Mock(**{"poll.return_value": 1, "returncode": 1}), 8063)
        with self.assertRaises(TimeoutError):
            server.wait_ready(mock.Mock(**{"poll.return_value": None}), 8063, timeout=0)

    def test_runtime_probe_is_weight_free_and_backend_specific(self):
        with mock.patch.object(server, "urlopen") as fetch, mock.patch.object(server, "serve") as serve, \
                mock.patch.object(server.shutil, "which", return_value="/bin/llama-server"), \
                mock.patch.object(subprocess, "run") as check, \
                mock.patch.object(sys, "argv", ["asr", "--a100-cores", "4,5", "--check-runtime"]):
            check.return_value.stdout = "--mmproj --mmproj-device --reasoning"
            with self.assertRaisesRegex(SystemExit, "SMT"):
                server.main()
            sys.argv.extend(["--backend", "gguf"])
            server.main()
            check.return_value.stdout = "--mmproj-url --mmproj-device --reasoning"
            with self.assertRaisesRegex(SystemExit, "GGUF"):
                server.main()
            fetch.assert_not_called()
            serve.assert_not_called()
            self.assertFalse((self.root / ".cache").exists())

    def test_original_server_rejects_gguf_before_download_but_accepts_smt(self):
        flags = "--mmproj --mmproj-device --reasoning --media-backend --smt-config-dir --version"
        binary = "/opt/llama/bin/llama-server"
        args = ["asr", "--a100-cores", "4,5", "--backend", "gguf", "--prepare"]
        with mock.patch.object(server.shutil, "which", return_value=binary), \
                mock.patch.object(server, "download") as download, mock.patch.object(server, "serve") as serve, \
                mock.patch.object(sys, "argv", args), mock.patch.object(subprocess, "run") as run:
            info = {"--help": flags, "--version": "version: 0.9.0-dev (build 12274, commit 98fa194d2)"}
            run.side_effect = lambda cmd, **kwargs: mock.Mock(stdout=info[cmd[1]])
            with self.assertRaisesRegex(SystemExit, "--backend smt"):
                server.main()
            self.assertEqual(run.call_args.args[0], [binary, "--version"])
            self.assertEqual(server.check_runtime({}, "smt"), binary)
            info["--version"] = "version: 0.9.0-dev (build 12722, commit 8182ab69f)"
            self.assertEqual(server.check_runtime({}, "gguf"), binary)
            download.assert_not_called()
            serve.assert_not_called()

    def test_gguf_profile_uses_paired_files_without_smt_overlay(self):
        profile = self.root / "profile.json"
        profile.write_text(json.dumps(dict(self.profile, backend="gguf")))
        for name, size in ((server.GGUF_TEXT, 469072608), (server.GGUF_AUDIO, 214392544)):
            with (self.model / name).open("wb") as f:
                f.write(b"GGUF")
                f.truncate(size)
        args = ["asr", "--config", str(profile), "--model-dir", str(self.model)]
        with mock.patch.object(server.shutil, "which", return_value="/bin/llama-server"), \
                mock.patch.object(subprocess, "run") as check, mock.patch.object(server, "serve") as serve, \
                mock.patch.object(sys, "argv", args):
            check.return_value.stdout = "--mmproj --mmproj-device --reasoning"
            server.main()
            cmd, env, port = serve.call_args.args
            self.assertEqual(port, 8063)
            self.assertEqual(env["SPACEMIT_PERFER_CORE_ID"], "12,13")
            self.assertNotIn("--media-backend", cmd)
            for flag, value in {"-m": str(self.model.resolve() / server.GGUF_TEXT),
                                "--mmproj": str(self.model.resolve() / server.GGUF_AUDIO),
                                "--mmproj-device": "SPACEMIT0", "--reasoning": "off", "-t": "2", "-tb": "2"}.items():
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            (self.model / server.GGUF_AUDIO).write_bytes(b"GGUF")
            with self.assertRaisesRegex(SystemExit, "invalid GGUF weight"):
                server.main()
            args.extend(["--backend", "smt"])
            with self.assertRaisesRegex(SystemExit, "JSON profile"):
                server.main()
            serve.assert_called_once()
        with self.assertRaisesRegex(ValueError, "backend"):
            server.core_ids(dict(self.profile, backend="other"))

    def test_check_does_not_fetch_or_start(self):
        args = ["asr", "--a100-cores", "4,5", "--model-dir", str(self.model), "--check"]
        help_text = mock.Mock(stdout="--media-backend --smt-config-dir")
        with mock.patch.object(server, "urlopen") as fetch, mock.patch.object(server, "serve") as serve, \
                mock.patch.object(server.shutil, "which", return_value="/bin/llama-server"), \
                mock.patch.object(subprocess, "run", return_value=help_text), mock.patch.object(sys, "argv", args):
            server.main()
            fetch.assert_not_called()
            serve.assert_not_called()


if __name__ == "__main__":
    unittest.main()
