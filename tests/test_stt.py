import io
import unittest
from unittest.mock import Mock, patch

from model_download import MODEL_REVISION
from reporting import Reporter
from stt import load_model


class ModelLoadingTests(unittest.TestCase):
    @patch("stt.prepare_model")
    def test_assets_prepared_before_offline_model_load(self, prepare):
        factory = Mock()
        factory.from_pretrained.side_effect = lambda *a, **kw: (
            self.assertTrue(prepare.called) or Mock())
        load_model(factory, Reporter(True, io.StringIO()), device="cpu")
        options = factory.from_pretrained.call_args.kwargs
        self.assertTrue(options["local_files_only"])
        self.assertEqual(options["revision"], MODEL_REVISION)
        self.assertEqual(options["code_revision"], MODEL_REVISION)

    @patch("stt.prepare_model")
    def test_model_errors_do_not_trigger_a_second_network_load(self, prepare):
        for error in (OSError("Corrupt weights"), RuntimeError("Out of memory")):
            with self.subTest(error=error):
                factory = Mock()
                factory.from_pretrained.side_effect = error
                with self.assertRaises(type(error)):
                    load_model(factory, Reporter(True, io.StringIO()))
                self.assertEqual(factory.from_pretrained.call_count, 1)
