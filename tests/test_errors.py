import unittest

from core.errors import (
    AppError, ERROR_MESSAGES, INPUT_NOT_FOUND, MODEL_DOWNLOAD_FAILED,
    WARNING_MESSAGES,
)


class ErrorCatalogTests(unittest.TestCase):
    def test_catalog_contains_codes_for_cli_and_gui_failures(self):
        self.assertEqual(set(ERROR_MESSAGES) | set(WARNING_MESSAGES), {
            "input_not_found",
            "input_required",
            "invalid_input_type",
            "media_tools_missing",
            "no_audio_stream",
            "audio_read_failed",
            "gpu_out_of_memory",
            "model_download_failed",
            "model_unavailable",
            "output_permission_denied",
            "unexpected_error",
            "process_start_failed",
            "process_failed",
            "process_killed",
            "insufficient_memory",
            "no_speech",
        })

    def test_catalog_templates_can_be_formatted_for_each_known_code(self):
        contexts = {
            "input_not_found": {"path": "input.wav"},
            "model_download_failed": {"filename": "model.safetensors"},
            "model_unavailable": {"name": "whisper"},
            "insufficient_memory": {"required": "5.8", "available": "4.2"},
        }
        for code, message in ERROR_MESSAGES.items():
            with self.subTest(code=code):
                self.assertTrue(message.format(**contexts.get(code, {})))

    def test_input_error_message_is_formatted_from_catalog_context(self):
        error = AppError(INPUT_NOT_FOUND, path="lecture.wav")
        self.assertEqual(str(error), ERROR_MESSAGES[INPUT_NOT_FOUND].format(
            path="lecture.wav"))

    def test_download_error_message_is_formatted_from_catalog_context(self):
        error = AppError(MODEL_DOWNLOAD_FAILED, filename="model.safetensors")
        self.assertIn("model.safetensors", str(error))
        self.assertIn(ERROR_MESSAGES[MODEL_DOWNLOAD_FAILED].split("{")[0], str(error))
