from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

CONFIG_PATH = Path(__file__).resolve().parents[1] / "helion" / "runtime" / "config.py"
_spec = importlib.util.spec_from_file_location("helion_runtime_config", CONFIG_PATH)
assert _spec is not None and _spec.loader is not None
_config_mod = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _config_mod
_spec.loader.exec_module(_config_mod)
Config = _config_mod.Config


class TestConfigSaveAndFromDict(unittest.TestCase):
    def test_save_and_load_overwrites_existing_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "nested" / "config.json"
            first = Config(block_sizes=[32], num_warps=4)
            first.save(target)
            self.assertEqual(Config.load(target), first)

            second = Config(block_sizes=[64], num_warps=8)
            second.save(target)
            self.assertEqual(Config.load(target), second)
            self.assertEqual(list(target.parent.glob("tmp.*")), [])

    def test_save_serialization_error_leaves_no_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "config.json"
            bad = Config.from_dict({"bad": object()})
            with self.assertRaises(TypeError):
                bad.save(target)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(tmp_dir).iterdir()), [])

    def test_save_replace_error_cleans_up_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "config.json"
            cfg = Config(block_sizes=[32])
            with patch.object(
                _config_mod.os, "replace", side_effect=OSError("simulated replace failure")
            ):
                with self.assertRaises(OSError):
                    cfg.save(target)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(tmp_dir).iterdir()), [])

    def test_from_dict_preserves_subclass(self) -> None:
        class CustomConfig(Config):
            pass

        cfg = CustomConfig.from_dict({"block_sizes": [16]})
        self.assertIsInstance(cfg, CustomConfig)
        self.assertEqual(cfg.block_sizes, [16])


if __name__ == "__main__":
    unittest.main()
