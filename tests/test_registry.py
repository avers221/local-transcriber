"""The registry lists a backend only when its local asset probe passes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from models import gigaam, registry


class RegistryTests(unittest.TestCase):
    def test_backend_whose_probe_fails_is_not_listed(self):
        absent = SimpleNamespace(NAME="absent", is_available=lambda: False)
        with patch.object(registry, "BACKENDS", (gigaam, absent)):
            self.assertEqual(
                [model.NAME for model in registry.available_models()], ["gigaam"])

    def test_backend_whose_probe_passes_is_listed_next_to_gigaam(self):
        present = SimpleNamespace(NAME="present", is_available=lambda: True)
        with patch.object(registry, "BACKENDS", (gigaam, present)):
            self.assertEqual(
                [model.NAME for model in registry.available_models()],
                ["gigaam", "present"])

    def test_gigaam_constants_remain_importable_as_aliases(self):
        from models.model_download import MODEL_FILES, MODEL_ID, MODEL_REVISION

        self.assertIs(MODEL_ID, gigaam.MODEL_ID)
        self.assertIs(MODEL_REVISION, gigaam.MODEL_REVISION)
        self.assertIs(MODEL_FILES, gigaam.MODEL_FILES)


if __name__ == "__main__":
    unittest.main()
