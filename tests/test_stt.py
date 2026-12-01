import io
import json
import unittest
from unittest.mock import Mock

from reporting import Reporter
from stt import load_model


class ModelLoadingTests(unittest.TestCase):
    def test_cached_model_does_not_access_network(self):
        factory = Mock()
        stream = io.StringIO()
        load_model(factory, Reporter(True, stream), device="cpu")
        self.assertEqual(factory.from_pretrained.call_count, 1)
        self.assertTrue(factory.from_pretrained.call_args.kwargs["local_files_only"])
        self.assertNotIn("model_downloading", stream.getvalue())

    def test_missing_cache_announces_download_before_network_call(self):
        factory = Mock()
        stream = io.StringIO()

        def load(*args, **kwargs):
            if kwargs.get("local_files_only"):
                raise OSError("Not cached")
            self.assertIn("model_downloading", stream.getvalue())
            return Mock()

        factory.from_pretrained.side_effect = load
        load_model(factory, Reporter(True, stream))
        events = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([e["stage"] for e in events],
                         ["model_loading", "model_downloading"])

    def test_runtime_error_is_not_mistaken_for_missing_cache(self):
        factory = Mock()
        factory.from_pretrained.side_effect = RuntimeError("Out of memory")
        with self.assertRaises(RuntimeError):
            load_model(factory, Reporter(True, io.StringIO()))
        self.assertEqual(factory.from_pretrained.call_count, 1)
