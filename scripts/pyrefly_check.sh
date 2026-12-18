#!/bin/bash
# Wrapper for pyrefly check.
# macOS lacks Triton and CuTe; ROCm uses Triton but may omit CuTe.
EXTRA=()
if [ "$(uname -s)" = "Darwin" ]; then
  for mod in triton "triton.*" cutlass "cutlass.*" mlx "mlx.*" mlx_lm "mlx_lm.*"; do
    EXTRA+=(--ignore-missing-imports "$mod")
  done
elif [ "${USE_ROCM:-0}" = "1" ] || python -c 'import torch, sys; sys.exit(not torch.version.hip)' 2>/dev/null; then
  # CLI patterns replace the config's ignore-missing-imports, so include
  # MLX and mlx-lm (the optional macOS baselines) along with the CuTe
  # dependencies.
  for mod in mlx mlx_lm cutlass cuda tvm_ffi; do
    if ! python -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec(sys.argv[1]) is None)' "$mod"; then
      EXTRA+=(--ignore-missing-imports "$mod" --ignore-missing-imports "$mod.*")
    fi
  done
fi
exec pyrefly check "${EXTRA[@]}"
