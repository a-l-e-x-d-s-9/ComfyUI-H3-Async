import concurrent.futures
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import devices
import worker

spec = importlib.util.spec_from_file_location("async_h3", ROOT / "__init__.py")
plugin = importlib.util.module_from_spec(spec)
mm = Mock()
with patch.dict(sys.modules, {"async_h3": plugin, "nodes": Mock(), "server": Mock(), "folder_paths": SimpleNamespace(__file__=__file__),
                             "comfy": SimpleNamespace(model_management=mm),
                             "comfy.model_management": mm, "comfy.cli_args": Mock()}):
    spec.loader.exec_module(plugin)


class TestOutput(unittest.TestCase):
    def setUp(self):
        self.render = devices.Card(2, "render", "NVIDIA A", 16384, 15000)
        self.secondary = devices.Card(0, "decode", "NVIDIA B", 8192, 6100)
        self.devices = [self.render, self.secondary]

    def test_auto_and_manual(self):
        for choice in (devices.AUTO, self.secondary.label, 0):
            self.assertEqual(devices.select(self.devices, "render", choice, False), "decode")
        self.assertEqual(devices.select([self.render], "render", devices.AUTO, True), "render")
        self.assertEqual(devices.select(self.devices, "render", devices.RENDER, False), "render")
        with self.assertRaises(ValueError):
            devices.select([self.render], "render", devices.AUTO, False)

    def test_reject_missing_or_render_choice(self):
        for choice in (self.render.label, 2, 9, "unknown"):
            with self.assertRaises(ValueError):
                devices.select(self.devices, "render", choice, True)
        different = devices.Card(0, "other", "NVIDIA B", 8192, 6100)
        with self.assertRaises(ValueError):
            devices.select([self.render, different], "render", self.secondary.label, True)

    def test_release_after_worker_error(self):
        with tempfile.TemporaryDirectory() as d:
            job = plugin.Job(Path(d), Path(d)/"file.mp4", True, "client", "22", "wf", True)
            release = Mock()
            with patch.object(plugin.subprocess, "run", side_effect=RuntimeError()), self.assertLogs(level="ERROR"):
                with self.assertRaises(RuntimeError):
                    job.run("test", release)
            release.assert_called_once()
            self.assertTrue((Path(d)/"decode.log").exists())
            args = plugin.PromptServer.instance.send_sync.call_args.args
            self.assertEqual(args[2], "client")
            self.assertEqual(args[1]["state"], "waiting")
            self.assertNotIn("filename", args[1])

    def test_retry_once_or_keep(self):
        for retry in (True, False):
            failed = concurrent.futures.Future()
            failed.set_exception(RuntimeError())
            job = Mock(fallback=retry, folder=Path("job"))
            with patch.object(plugin, "pending", (job, failed)), patch.object(plugin, "render_id", return_value="R"):
                if retry:
                    with self.assertLogs(level="WARNING"):
                        plugin.drain()
                    job.synchronous.assert_called_once_with("R")
                else:
                    with self.assertRaises(RuntimeError):
                        plugin.drain()
                    job.synchronous.assert_not_called()
                self.assertIsNone(plugin.pending)

    def test_optional_llm(self):
        with patch.object(plugin.nodes, "NODE_CLASS_MAPPINGS", {}):
            plugin.reserve("gpu")()
        cls = Mock()
        with patch.object(plugin.nodes, "NODE_CLASS_MAPPINGS", {"LocalVideoPrompt": cls}):
            plugin.reserve("gpu")()
            cls.reserve_decode_gpu.assert_called_once_with("gpu")
            cls.reserve_decode_gpu.return_value.assert_called_once()

    def test_no_broadcast(self):
        with patch.object(plugin.PromptServer.instance, "send_sync") as send:
            for client, preview in ((None, True), ("abc", False)):
                plugin.Job(Path("job"), Path("file"), True, client, 1, "wf", preview).notify("saved")
            send.assert_not_called()

    def test_media(self):
        for fps in (24, 30):
            with tempfile.TemporaryDirectory() as d:
                dest = Path(d) / "example.mp4"
                data = {"output": str(dest), "metadata": {"workflow": {"test": "a=b;c#d"}},
                        "fps": fps, "crf": 20, "preset": "fast"}
                frames, wave = torch.zeros(24, 64, 64, 3), torch.zeros(1, 2, 32000)
                worker.encode(data, frames, wave)
                info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                   "-show_format", "-of", "json", str(dest)]))
                video, audio = info["streams"]
                self.assertEqual(int(video["nb_frames"]), fps)
                self.assertEqual(audio["channels"], 2)
                self.assertEqual(float(video["duration"]), 1)
                self.assertEqual(json.loads(info["format"]["tags"]["workflow"]), data["metadata"]["workflow"])
                with self.assertRaises(FileExistsError):
                    worker.encode(data, frames, wave)


if __name__ == "__main__":
    unittest.main()
