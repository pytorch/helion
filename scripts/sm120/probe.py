"""Exercise the actual offline boundary and CUDA path without fetching any code."""

from __future__ import annotations

import errno
from pathlib import Path
import socket
import subprocess

import torch


def main() -> None:
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("unexpected network interface")
    try:
        with socket.socket(socket.AF_VSOCK):
            raise RuntimeError("VM sockets not blocked")
    except OSError as error:
        if error.errno != errno.EPERM:
            raise
    if any(Path(name).exists() for name in ("/mnt/c", "/run/WSL", "/init")):
        raise RuntimeError("host integration is visible")
    with socket.socket() as local:
        local.bind(("127.0.0.1", 0))
    subprocess.run(["nvcc", "--version"], check=True)
    subprocess.run(["g++", "--version"], check=True)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("expected one SM120 GPU")
    if torch.ones(4, device="cuda").sum().item() != 4:
        raise RuntimeError("failed CUDA smoke test")
    print("Offline, loopback only, VM sockets blocked:", torch.cuda.get_device_name())


if __name__ == "__main__":
    main()
