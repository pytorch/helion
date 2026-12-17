from __future__ import annotations

import os
import unittest

import pytest

from helion.inductor import config as helion_config
from helion.inductor.codegen.kernel import _kernel_header

pytestmark = pytest.mark.cpu_only


class TestInductorConfigModel(unittest.TestCase):
    def test_searching_kernels_name_the_config_model(self) -> None:
        with helion_config.patch(
            config_model="builtin", config_model_top_k=2, autotune_effort="quick"
        ):
            _, settings = _kernel_header()
        self.assertIn("autotune_config_model='builtin'", settings)
        self.assertIn("autotune_config_model_top_k=2", settings)
        # A file's path, made absolute: other processes load the kernel.
        with helion_config.patch(config_model="models/m.json", autotune_effort="quick"):
            _, settings = _kernel_header()
        self.assertIn(
            f"autotune_config_model={os.path.abspath('models/m.json')!r}", settings
        )
        self.assertIn("autotune_config_model_top_k=1", settings)

    def test_others_do_not(self) -> None:
        # Off by default, and nothing to choose for a kernel that searches
        # nothing.
        with helion_config.patch(autotune_effort="quick"):
            _, settings = _kernel_header()
        self.assertNotIn("autotune_config_model", settings)
        with helion_config.patch(config_model="builtin", autotune_effort="none"):
            _, settings = _kernel_header()
        self.assertNotIn("autotune_config_model", settings)


if __name__ == "__main__":
    unittest.main()
