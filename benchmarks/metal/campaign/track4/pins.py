"""What Track 4 measures, pinned: the checkpoints (repository, revision, files and their
SHA-256), the reference engines, the hub of Helion kernels, stock Transformers' kernels, the
text of the correctness check, and the measurements.

Each checkpoint is run by stock Transformers (the baseline), by Transformers + Helion and by
the engine whose format it is: llama.cpp for GGUF files, mlx-lm for mlx 4-bit checkpoints, so
every engine reads the same bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any
from typing import TypedDict


@dataclass(frozen=True)
class Checkpoint:
    name: str
    panel: str  # "gguf": against llama.cpp; "mlx4": against mlx-lm
    label: str  # the report's name for it
    repo: str
    revision: str
    # The files the engines read, and their SHA-256 (Git LFS ids): a GGUF checkpoint is one
    # file; an mlx checkpoint is its safetensors shards (its small JSON files are pinned by
    # the revision).
    files: dict[str, str] = field(default_factory=dict)

    @property
    def reference(self) -> str:
        return "llamacpp" if self.panel == "gguf" else "mlxlm"

    @property
    def patterns(self) -> list[str]:
        """The files of the repository the engines read (what to download)."""
        if self.panel == "gguf":
            return [self.gguf_file]
        return ["*.json", "*.safetensors"]

    @property
    def gguf_file(self) -> str:
        assert self.panel == "gguf"
        (name,) = self.files
        return name


CHECKPOINTS = {
    c.name: c
    for c in (
        Checkpoint(
            "llama31-8b-gguf",
            "gguf",
            "Llama-3.1-8B Q4_K_M",
            "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
            "bf5b95e96dac0462e2a09145ec66cae9a3f12067",
            {
                "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf": "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c"
            },
        ),
        Checkpoint(
            "llama31-8b-mlx4",
            "mlx4",
            "Llama-3.1-8B 4-bit",
            "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
            "241a666dad6cb93c8ff213d39a7f34a36bf26db4",
            {
                "model.safetensors": "08eff50fa4eb1fe499ead69eaeb4c5177ae82f218da0b55e0e31d7a989debb92"
            },
        ),
        Checkpoint(
            "gemma3-12b-gguf",
            "gguf",
            "Gemma-3-12B Q4_K_M",
            "unsloth/gemma-3-12b-it-GGUF",
            "d15e4c7dc21dc55d56bf8549db57a71ad8a2a35d",
            {
                "gemma-3-12b-it-Q4_K_M.gguf": "15b8fd9d8672cd4240c178c217ca781409291f34e353d2e913b29c7602ceb3ff"
            },
        ),
        Checkpoint(
            "qwen35-27b-gguf",
            "gguf",
            "Qwen3.5-27B Q4_K_M",
            "unsloth/Qwen3.5-27B-GGUF",
            "3221f178a6b842d04f1fb42f1c413534adcc0a6a",
            {
                "Qwen3.5-27B-Q4_K_M.gguf": "84b5f7f112156d63836a01a69dc3f11a6ba63b10a23b8ca7a7efaf52d5a2d806"
            },
        ),
        Checkpoint(
            "qwen35-27b-mlx4",
            "mlx4",
            "Qwen3.5-27B 4-bit",
            "mlx-community/Qwen3.5-27B-4bit",
            "45797d2985a12c55e6473686e9ea91b95e959553",
            {
                "model-00001-of-00003.safetensors": "19cea4e4dba56318d52d7a32844df29c191c2c8861108f970322af55fc996e36",
                "model-00002-of-00003.safetensors": "ba1d802762939303e82e6808ca90e81cc2d94a958a0dafdf9ee211e8b24e0a85",
                "model-00003-of-00003.safetensors": "31bba7a7e18308d2c9bfd53fe53a277fc2f3a4bc8d39d0995d792986cf134be4",
            },
        ),
        Checkpoint(
            "glimmer-30b-mlx4",
            "mlx4",
            "Muse Glimmer 30B 4-bit",
            "mlx-community/Muse-Glimmer-30B-4bit",
            "3e7677d7a40d348a3daba263a2b1c0aa41910710",
            {
                "model-00001-of-00004.safetensors": "72c99dc670867308f70aab212331e4dd0e19d46bf409a134da1848b9dbe47c91",
                "model-00002-of-00004.safetensors": "f2af4b82d578cee5eeeef3f0d3f139eae3adfc2fc2a27b52ec2ac5886e131cf4",
                "model-00003-of-00004.safetensors": "2892bb7971d20a7ecfd84a51404e0ae1f0863580562ccef58fdf444da25bc5a2",
                "model-00004-of-00004.safetensors": "6496c62ac6a229be31c784835c43077224e80750182c2693e29c08ddae455a31",
            },
        ),
    )
}


class Measurement(TypedDict):
    label: str
    phase: str
    tokens: int
    depth: int


# The measurements, batch 1, the same for every engine and in this order (the report's
# figure): decode of `tokens` greedy tokens after `depth` cached tokens (llama-bench's tg), in
# each of MODES: each step synchronized, or the engine's own generation loop (which may overlap
# a step with host work); verify, one synchronized forward over `tokens` new tokens against a
# cache of `depth` tokens (llama-bench's pp at a depth); and prefill of a prompt of `tokens`
# tokens into an empty cache.  Verify and prefill compute the logits of the last position only,
# as llama-bench's pp does.
MODES = ("synced", "own loop")

MEASUREMENTS: tuple[Measurement, ...] = (
    {"label": "tg128", "phase": "decode", "tokens": 128, "depth": 0},
    {"label": "verify1", "phase": "verify", "tokens": 1, "depth": 1024},
    {"label": "verify4", "phase": "verify", "tokens": 4, "depth": 1024},
    {"label": "verify16", "phase": "verify", "tokens": 16, "depth": 1024},
    {"label": "pp2048", "phase": "prefill", "tokens": 2048, "depth": 0},
)

# Decode's untimed repetitions before its timed ones, back to back after the cooldown: about
# DECODE_WARM x 128 tokens of continuous generation, so an engine whose GPU clock sags under
# sustained load is timed sagged, as a user's generation runs.  Verify and prefill keep a cooled
# start (one untimed repetition): a prompt, or one verify forward between drafts, is a short
# burst.  A run records it (its request's decode_warm).
DECODE_WARM = 5
# The first greedy tokens of each timed decode a record keeps (its measurement's token_ids), to
# compare the engines' decodes of the same prompt.
DECODE_TOKENS_KEPT = 32
# A prefill or verify forward longer than this many seconds (untimed or timed; a verify's cache
# fill included) heats the GPU by itself: the next timed forward then waits for the cooldown
# again (``engines.Pacing``), so that every timed prefill and verify forward starts on a cooled
# GPU.  Decode's forwards are one token each, and its repetitions run back to back by design.  A
# run records it (its request's long_forward_s).
LONG_FORWARD_S = 5.0
# A prefill-only run's clock-up for Transformers and mlx-lm: after the cooldown, this many
# seconds of dense float16 matmuls (``engines.measure_prefill_cooled``'s burst) right before the
# timed prompt, the same matrix shape, dtype and length whatever the engine's speed (an engine's
# own context forward takes 0.25 s for mlx-lm on Llama 3.1 8B, too short to bring the clock up,
# and 4 s for stock Transformers on Qwen3.5-27B GGUF, whose heat capped most of its prompt).
# llama.cpp's clock-up is its own fill of the context.  A prefill-only run records it (its
# request's prefill_clock_up_s).
CLOCK_UP_S = 1.0

# The install pins (benchmarks/metal/campaign/pins.json's install_track4): llama.cpp's
# release and build, the hub's commit, and the Transformers side's versions.
_INSTALL = json.loads((Path(__file__).resolve().parents[1] / "pins.json").read_text())[
    "install_track4"
]
LLAMA_CPP: dict[str, Any] = {
    **_INSTALL["llama_cpp"],
    # llama-bench's flags for every model: all layers on the GPU, flash attention, its
    # default f16 KV cache and batch sizes.
    "bench_args": ["-ngl", "99", "-fa", "on"],
}
# Whether the pinned hub's GGUF linears round their activations to float16 in calls of more than
# 16 rows by default (llama.cpp's matrix-matrix contract); the check's linear-input limit applies
# to them only then.
HUB_GGUF_FLOAT16: bool = _INSTALL["hub"]["gguf_float16_activations"]
HUB: dict[str, Any] = {
    **{k: _INSTALL["hub"][k] for k in ("url", "commit")},
    "gguf_float16_activations": HUB_GGUF_FLOAT16,
}
# The Hugging Face Kernels Hub kernels transformers 5.27 loads, by name: the panel whose
# checkpoints load them, the repository, the version (mlx's: version 2 in place of the version 1
# transformers 5.27 asks for, which has no build for torch 2.15 or later) and the revision.
# Stock Transformers runs them all; Transformers + Helion replaces the layers it covers and keeps
# the rest (the hub's keep_ggml).
STOCK_KERNELS: dict[str, dict[str, Any]] = {
    k: v for k, v in _INSTALL["stock_kernels"].items() if k != "note"
}
# The build of each stock kernel that torch 2.16 on Apple silicon loads.
STOCK_KERNEL_BUILD = "torch216-metal-aarch64-darwin"
VERSIONS: dict[str, str] = dict(
    p.split("==") for p in _INSTALL["packages"] if "==" in p
)

# The correctness check's text: WikiText-2 (raw) test split, as llama.cpp's CI fetches it.
TEXT: dict[str, Any] = {
    "repo": "ggml-org/ci",
    "repo_type": "dataset",
    "revision": "927b3642933080f1b0e811e2f916e14c292992f9",
    "file": "wikitext-2-raw-v1.zip",
    "sha256": "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11",
    "member": "wikitext-2-raw/wiki.test.raw",
    # llama-perplexity's chunking: each chunk a fresh context of n_ctx tokens starting with
    # BOS, the predictions of its second half compared.
    "n_ctx": 512,
    "chunks": 4,
}

# Top-1 agreement with the reference engine below which a checkpoint's cells fail.
TOP1_GATE = 0.95


def sha256_file(path: Path, cache: dict[str, dict[str, object]] | None = None) -> str:
    """SHA-256 of ``path``; ``cache`` (keyed by path, checked against size and mtime) spares
    rehashing a multi-gigabyte file on every run."""
    st = path.stat()
    key = str(path.resolve())
    hit = (cache or {}).get(key)
    if hit and hit.get("size") == st.st_size and hit.get("mtime") == st.st_mtime:
        return str(hit["sha256"])
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    digest = h.hexdigest()
    if cache is not None:
        cache[key] = {"size": st.st_size, "mtime": st.st_mtime, "sha256": digest}
    return digest


def checkpoint_dir(c: Checkpoint) -> Path | None:
    """The local snapshot of ``c`` at its pinned revision (Hugging Face cache), or None."""
    from huggingface_hub import snapshot_download  # pyrefly: ignore[missing-import]

    # snapshot_download raises LocalEntryNotFoundError (a FileNotFoundError) for a missing or
    # incomplete snapshot; any other error is a bug to see.
    try:
        return Path(
            snapshot_download(
                c.repo,
                revision=c.revision,
                local_files_only=True,
                allow_patterns=c.patterns,
            )
        )
    except OSError:
        return None


def checkpoint_problem(
    c: Checkpoint, cache: dict[str, dict[str, object]]
) -> str | None:
    """Why ``c`` cannot be read as pinned: not downloaded, or a file whose SHA-256 differs."""
    root = checkpoint_dir(c)
    if root is None:
        return (
            f"{c.repo}@{c.revision[:9]} is not downloaded (benchmarks/metal/README.md)"
        )
    for name, digest in c.files.items():
        path = root / name
        if not path.exists():
            return f"{c.repo}@{c.revision[:9]}: {name} is missing"
        got = sha256_file(path, cache)
        if got != digest:
            return f"{c.repo}@{c.revision[:9]}: {name} has SHA-256 {got}, not {digest}"
    return None


def stock_kernel_dir(name: str) -> Path | None:
    """The local snapshot of the stock kernel ``name`` at its pinned revision with its torch
    2.16 build (Hugging Face cache), or None (also without huggingface_hub, or one too old for
    the kernel repository type)."""
    try:
        from huggingface_hub import snapshot_download  # pyrefly: ignore[missing-import]
    except ImportError:
        return None
    k = STOCK_KERNELS[name]
    try:
        root = Path(
            snapshot_download(
                k["repo"],
                revision=k["revision"],
                repo_type="kernel",
                local_files_only=True,
                allow_patterns=[f"build/{STOCK_KERNEL_BUILD}/*"],
            )
        )
    except (OSError, ValueError):
        return None
    return root if (root / "build" / STOCK_KERNEL_BUILD).is_dir() else None


def local_kernels() -> str:
    """kernels' ``LOCAL_KERNELS`` override that loads each downloaded stock kernel from its
    pinned snapshot, whatever version transformers asks for ("" when none is; the preflight
    refuses a run whose checkpoints need one that is not)."""
    dirs = {name: stock_kernel_dir(name) for name in STOCK_KERNELS}
    return ":".join(
        f"{STOCK_KERNELS[name]['repo']}={d}"
        for name, d in dirs.items()
        if d is not None
    )


def stock_kernels_problem(panels: set[str]) -> str | None:
    """Why a stock kernel the checkpoints of ``panels`` load is not downloaded at its pinned
    build, or None."""
    for name, k in STOCK_KERNELS.items():
        if k["panel"] in panels and stock_kernel_dir(name) is None:
            return (
                f"{k['repo']}@{k['revision'][:9]} ({STOCK_KERNEL_BUILD}) is not downloaded "
                "(benchmarks/metal/README.md)"
            )
    return None


def llama_cpp_dir() -> Path:
    """Where llama.cpp's binaries are: ``$LLAMA_CPP_BIN`` or ``../llama.cpp/build/bin``
    beside the Helion checkout."""
    default = Path(__file__).resolve().parents[4].parent / "llama.cpp" / "build" / "bin"
    return Path(os.environ.get("LLAMA_CPP_BIN", default)).expanduser()


def llama_cpp_problem() -> str | None:
    """Why llama.cpp's binaries are not the pinned build, or None."""
    bench = llama_cpp_dir() / "llama-bench"
    for name in LLAMA_CPP["targets"]:
        if not (llama_cpp_dir() / name).exists():
            return f"{llama_cpp_dir() / name} is missing (benchmarks/metal/README.md)"
    out = subprocess.run(
        [str(bench), "--version"], capture_output=True, text=True, timeout=60
    )
    commit = llama_cpp_commit(out.stdout + out.stderr)
    if commit is None or not LLAMA_CPP["commit"].startswith(commit):
        return (
            f"{bench} reports commit {commit or '?'}, not "
            f"{LLAMA_CPP['tag']} ({LLAMA_CPP['commit'][:9]})"
        )
    return None


def llama_cpp_commit(version: str) -> str | None:
    """The commit in llama.cpp's ``--version`` output ("version: 1.1.1-dev (build 1, commit
    ea41754)"), or None."""
    match = re.search(r"commit ([0-9a-f]{7,40})", version)
    return match[1] if match else None


def hub_problem() -> str | None:
    """Why the installed transformers-helion-kernels-hub is not the pinned commit: it is an
    editable install of a clone (it builds its kernels from the clone's ``kernels/``), which
    must be a clean checkout at the commit."""
    try:
        dist = importlib.metadata.distribution("transformers-helion-kernels-hub")
    except importlib.metadata.PackageNotFoundError:
        return "transformers-helion-kernels-hub is not installed"
    raw = dist.read_text("direct_url.json")
    info = json.loads(raw) if raw else {}
    commit = (info.get("vcs_info") or {}).get("commit_id")
    if commit is None and (info.get("dir_info") or {}).get("editable"):
        src = Path(info["url"].removeprefix("file://"))
        commit = subprocess.run(
            ["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(src), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if dirty:
            return f"the hub checkout {src} has local changes"
    if commit != HUB["commit"]:
        return f"transformers-helion-kernels-hub is at {commit}, not {HUB['commit']}"
    return None


def versions_problem() -> str | None:
    """Why an installed package is not Track 4's pinned version, or None."""
    for name, want in VERSIONS.items():
        try:
            have = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return f"{name} is not installed (Track 4 pins {want})"
        if have != want:
            return f"{name} {have} is installed; Track 4 pins {want}"
    return None
