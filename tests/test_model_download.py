import io
import json
import importlib
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import unittest
from unittest.mock import patch

from huggingface_hub import file_download
from huggingface_hub.errors import LocalEntryNotFoundError

from stt_app.model_download import (MODEL_FILES, MODEL_REVISION, download_progress,
                                    prepare_model)
from stt_app.errors import AppError, ERROR_MESSAGES, MODEL_DOWNLOAD_FAILED
from stt_app.messages import DOWNLOAD_MESSAGES
from stt_app.reporting import Reporter


class DownloadTests(unittest.TestCase):
    def test_actual_http_download_emits_byte_events(self):
        payload = b"test model bytes"

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stream = io.StringIO()
        received = io.BytesIO()
        try:
            with download_progress(Reporter(True, stream)):
                file_download.http_get(f"http://127.0.0.1:{server.server_port}/weights",
                                       received, expected_size=len(payload))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        self.assertEqual(received.getvalue(), payload)
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(events[-1]["downloaded_bytes"], len(payload))
        self.assertEqual(events[-1]["total_bytes"], len(payload))

    def test_cached_assets_never_access_network(self):
        with patch("huggingface_hub.hf_hub_download", return_value="cached") as get:
            stream = io.StringIO()
            prepare_model(Reporter(True, stream))
        self.assertEqual(get.call_count, len(MODEL_FILES))
        self.assertTrue(all(c.kwargs["local_files_only"] for c in get.call_args_list))
        self.assertTrue(all(c.kwargs["revision"] == MODEL_REVISION for c in get.call_args_list))
        self.assertNotIn("model_downloading", stream.getvalue())

    def test_downloads_only_missing_inference_files(self):
        stream = io.StringIO()

        def get(**kwargs):
            if kwargs.get("local_files_only") and kwargs["filename"] == "vad.safetensors":
                raise LocalEntryNotFoundError("Missing")
            if not kwargs.get("local_files_only"):
                self.assertIn("model_downloading", stream.getvalue())
            return "cached"

        with patch("huggingface_hub.hf_hub_download", side_effect=get) as calls:
            prepare_model(Reporter(True, stream))
        online = [c for c in calls.call_args_list if not c.kwargs.get("local_files_only")]
        self.assertEqual([c.kwargs["filename"] for c in online], ["vad.safetensors"])

    def test_byte_events_even_when_terminal_progress_is_disabled(self):
        stream = io.StringIO()
        progress_module = importlib.import_module("huggingface_hub.utils.tqdm")
        original = progress_module.tqdm
        with download_progress(Reporter(True, stream)):
            with file_download._get_progress_bar_context(
                    total=100, initial=20, desc="weights", log_level=logging.ERROR) as bar:
                bar.update(30)
        self.assertIs(progress_module.tqdm, original)
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(events[0]["downloaded_bytes"], 20)
        self.assertEqual(events[-1]["downloaded_bytes"], 50)
        self.assertEqual(events[-1]["total_bytes"], 100)

    def test_no_fake_completion_on_failure_and_hook_is_restored(self):
        stream = io.StringIO()
        progress_module = importlib.import_module("huggingface_hub.utils.tqdm")
        original = progress_module.tqdm
        with self.assertRaises(OSError), download_progress(Reporter(True, stream)):
            with file_download._get_progress_bar_context(
                    total=100, desc="weights", log_level=logging.ERROR) as bar:
                bar.update(10)
                raise OSError("Connection lost")
        self.assertIs(progress_module.tqdm, original)
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(events[-1]["downloaded_bytes"], 10)

    def test_download_failure_is_not_reported_as_success(self):
        stream = io.StringIO()

        def get(**kwargs):
            if kwargs.get("local_files_only"):
                raise LocalEntryNotFoundError("Missing")
            raise OSError("Connection lost")

        with patch("huggingface_hub.hf_hub_download", side_effect=get):
            with self.assertRaises(AppError) as raised:
                prepare_model(Reporter(True, stream))
        self.assertEqual(str(raised.exception), ERROR_MESSAGES[MODEL_DOWNLOAD_FAILED].format(
            filename=MODEL_FILES[0]))
        self.assertEqual(raised.exception.code, MODEL_DOWNLOAD_FAILED)
        self.assertNotIn(DOWNLOAD_MESSAGES["downloaded"], stream.getvalue())

    def test_download_failure_has_stable_code_and_preserves_cause(self):
        cause = OSError("connection refused")

        def get(**kwargs):
            if kwargs.get("local_files_only"):
                raise LocalEntryNotFoundError("Missing")
            raise cause

        with patch("huggingface_hub.hf_hub_download", side_effect=get):
            with self.assertRaises(RuntimeError) as raised:
                prepare_model(Reporter(True, io.StringIO()))
        self.assertEqual(raised.exception.code, MODEL_DOWNLOAD_FAILED)
        self.assertIs(raised.exception.__cause__, cause)

    def test_cache_permission_error_is_not_reclassified_as_download_or_output_failure(self):
        with patch("huggingface_hub.hf_hub_download", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                prepare_model(Reporter(True, io.StringIO()))

    def test_download_permission_error_is_not_mislabeled_as_network_failure(self):
        def get(**kwargs):
            if kwargs.get("local_files_only"):
                raise LocalEntryNotFoundError("Missing")
            raise PermissionError("cache access denied")

        with patch("huggingface_hub.hf_hub_download", side_effect=get):
            with self.assertRaises(PermissionError):
                prepare_model(Reporter(True, io.StringIO()))
