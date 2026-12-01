"""``python -m helion.inductor.tuner FD``: helion.inductor's tuner process,
which runs the searches its parent sends on the connection FD
(helion.inductor.tuner)."""

from __future__ import annotations

import sys

from helion.inductor.tuner import serve

if __name__ == "__main__":
    serve(int(sys.argv[1]))
