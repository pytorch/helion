"""Run Helion-free generated code (``to_code(allow_helion_deps=False)``)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap

import torch

from . import DEVICE


def run_without_helion(
    code: str, entrypoint: str, inputs: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """What ``entrypoint`` of the standalone module ``code`` returns for
    ``inputs``, run in a subprocess where importing ``helion`` is blocked."""
    with tempfile.TemporaryDirectory() as tmp:
        module, given, result = (
            Path(tmp) / name for name in ("generated.py", "inputs.pt", "result.pt")
        )
        module.write_text(code)
        torch.save(inputs, given)
        script = textwrap.dedent(f"""
            import sys
            # Poison the helion package so any leftover dependency fails loudly.
            sys.modules["helion"] = None
            import importlib.util
            import torch

            spec = importlib.util.spec_from_file_location("_standalone", {str(module)!r})
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            torch.save(mod.{entrypoint}(*torch.load({str(given)!r})), {str(result)!r})
            print("STANDALONE_OK")
        """)
        finished = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        if "STANDALONE_OK" not in finished.stdout:
            raise AssertionError(
                f"standalone run failed:\nstdout:\n{finished.stdout}\n"
                f"stderr:\n{finished.stderr}"
            )
        return torch.load(result)


def run_add_without_helion(code: str, entrypoint: str, shape: tuple[int, int]) -> None:
    """Run an **add** standalone in a subprocess where importing ``helion`` is
    blocked, proving zero Helion runtime dependency and the right result. Specific
    to add kernels -- it hardcodes the ``x + y`` reference."""
    torch.manual_seed(0)
    x = torch.randn(shape, device=DEVICE, dtype=torch.bfloat16)
    y = torch.randn(shape, device=DEVICE, dtype=torch.bfloat16)
    torch.testing.assert_close(run_without_helion(code, entrypoint, (x, y)), x + y)
