"""Pure-JAX export path for Helion-generated Pallas kernels.

The torch-tensor launchers (``default_pallas_*_launcher``) compile a
``pl.pallas_call`` and wrap it in a ``JaxCallable`` so that torch tensor
inputs/outputs cross the torch<->JAX boundary.  This module reuses the
same compile step (``_pallas_compile_jit_fn``) but skips the JaxCallable
wrap so the kernel can be invoked from inside a ``jax.jit`` with JAX
arrays directly — exposed via ``Kernel.jax_fn``.

The Helion-generated wrapper is torch-flavoured (it calls
``q.size(-2)``, ``q.reshape(...)``, ``torch.empty_like(...)``).  To run
that wrapper unchanged on JAX inputs, we wrap each input in a
``_JaxExportTensor`` — a ``torch.Tensor`` subclass whose storage is
``device='meta'`` (so torch operations only touch shape/dtype) but
which carries the underlying JAX array on the side.  Operations the
wrapper performs that return a tensor we will later read back into
JAX are intercepted via ``__torch_function__``. The adapter handles
views and padding, and ``_JaxFactories`` handles local allocations.
Pure-shape introspection (``.size()``, ``.shape``, ``.ndim``,
``.dim()``) is left to the meta storage (it carries shape).  Anything
else falls through to torch's meta backend, which will raise from
``func`` itself if real storage is needed; if a future Helion
codegen change starts emitting a new tensor-returning op in the
host wrapper, that op needs adding to the intercept list here.

The export launcher recognises these adapters, extracts the JAX
arrays, drives the Pallas call, and re-wraps the JAX outputs as
adapters so the wrapper's trailing ``out.view(...)`` propagates the
JAX side correctly.
"""

from __future__ import annotations

from inspect import getattr_static
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..kernel import Kernel
    from .launcher import _BlockSpecInfo


# These operations partition an axis into consecutive, disjoint slices.
_PARTITION_OPS = (
    torch.chunk,
    torch.Tensor.chunk,
    torch.split,
    torch.Tensor.split,
    torch.split_with_sizes,
    torch.Tensor.split_with_sizes,
    torch.unbind,
    torch.Tensor.unbind,
)

# Torch dispatches properties through their descriptor getters. All of
# these views only reorder axes for the real dtypes supported by the adapter.
_PERMUTATION_OPS = (
    torch.transpose,
    torch.Tensor.transpose,
    torch.permute,
    torch.Tensor.permute,
    torch.t,
    torch.Tensor.t,
    torch.swapaxes,
    torch.Tensor.swapaxes,
    torch.swapdims,
    torch.Tensor.swapdims,
    torch.movedim,
    torch.Tensor.movedim,
    torch.moveaxis,
    torch.Tensor.moveaxis,
    torch.adjoint,
    torch.Tensor.adjoint,
    *(getattr_static(torch.Tensor, name).__get__ for name in ("T", "mT", "H", "mH")),
)

_TORCH_TO_JNP_DTYPE: dict[torch.dtype, object] | None = None
_JNP_TO_TORCH_DTYPE: dict[object, torch.dtype] | None = None


def _build_dtype_maps() -> tuple[dict[torch.dtype, object], dict[object, torch.dtype]]:
    """Return cached torch<->jnp dtype maps, building them on first use.

    Built lazily so importing this module never imports JAX (which is
    optional and TPU-only on most checkouts).
    """
    global _TORCH_TO_JNP_DTYPE, _JNP_TO_TORCH_DTYPE
    if _TORCH_TO_JNP_DTYPE is not None and _JNP_TO_TORCH_DTYPE is not None:
        return _TORCH_TO_JNP_DTYPE, _JNP_TO_TORCH_DTYPE
    import jax.numpy as jnp

    pairs: list[tuple[torch.dtype, object]] = [
        (torch.float32, jnp.float32.dtype),
        (torch.float64, jnp.float64.dtype),
        (torch.float16, jnp.float16.dtype),
        (torch.bfloat16, jnp.bfloat16.dtype),
        (torch.int8, jnp.int8.dtype),
        (torch.int16, jnp.int16.dtype),
        (torch.int32, jnp.int32.dtype),
        (torch.int64, jnp.int64.dtype),
        (torch.uint8, jnp.uint8.dtype),
        (torch.bool, jnp.bool_.dtype),
    ]
    _TORCH_TO_JNP_DTYPE = dict(pairs)
    _JNP_TO_TORCH_DTYPE = {j: t for t, j in pairs}
    return _TORCH_TO_JNP_DTYPE, _JNP_TO_TORCH_DTYPE


def _jnp_to_torch_dtype(jnp_dtype: object) -> torch.dtype:
    _, j2t = _build_dtype_maps()
    return j2t[jnp_dtype]


def _jax_view(source: object, target: torch.Tensor) -> object:
    """Mirror a Torch shape or dtype view, in either direction."""
    import jax
    import jax.numpy as jnp

    array = cast("jax.Array", source)
    if _jnp_to_torch_dtype(array.dtype) != target.dtype:
        # JAX's view wraps bitcast_convert_type, including regrouping the
        # trailing axis when the two element sizes differ. Never accept a
        # dtype that JAX would silently narrow (e.g. int64 without x64).
        dtype = _build_dtype_maps()[0].get(target.dtype)
        if (
            dtype is None
            or (canonical := jax.dtypes.canonicalize_dtype(dtype)) != dtype
        ):
            raise NotImplementedError(f"JAX cannot view this array as {target.dtype}")
        return array.view(canonical)
    if array.size != target.numel():
        # An expanded view reads its owner's current contents. Writes
        # go to the owner, never to a materialized broadcast.
        return jnp.broadcast_to(array, tuple(target.shape))
    return jnp.reshape(array, tuple(target.shape))


def _permutation_axes(source: torch.Tensor, view: torch.Tensor) -> tuple[int, ...]:
    # Use Torch's normalized permutation, including negative and keyword
    # axes. Equal (size, stride) pairs are interchangeable, but each input
    # axis must occur exactly once, even on singleton or expanded dimensions.
    axes: dict[tuple[int, int], list[int]] = {}
    for i, dim in enumerate(zip(source.shape, source.stride(), strict=True)):
        axes.setdefault(dim, []).append(i)
    return tuple(axes[dim].pop() for dim in zip(view.shape, view.stride(), strict=True))


class _JaxExportTensor(torch.Tensor):
    """A ``torch.Tensor`` subclass that carries a JAX array on the side.

    The underlying storage is ``device='meta'`` so all torch operations
    invoked by the Helion-generated wrapper see correct shape/dtype but
    perform no real compute on the torch side.  ``__torch_function__``
    intercepts the small set of operations the wrapper actually uses
    (``reshape``/``view``/indexing/``F.pad``) and mirrors them on
    the JAX array so the JAX side stays in sync.

    Use ``_JaxExportTensor.from_jax(arr, device=...)`` to construct one;
    use ``adapter._jax_arr`` (or :func:`_unwrap_jax` on a result) to
    recover the underlying JAX array.
    """

    _array: object
    _declared_device: torch.device
    _view_parent: _JaxExportTensor | None
    _view_index: tuple[object, ...] | None
    _view_permutation: tuple[int, ...] | None

    @staticmethod
    def from_jax(jax_arr: object, *, device: torch.device) -> _JaxExportTensor:
        torch_dtype = _jnp_to_torch_dtype(jax_arr.dtype)  # type: ignore[union-attr]
        meta = torch.empty(
            tuple(int(s) for s in jax_arr.shape),  # type: ignore[union-attr]
            dtype=torch_dtype,
            device="meta",
        )
        return _JaxExportTensor._from_meta(meta, jax_arr, device)

    @staticmethod
    def _from_meta(
        meta: torch.Tensor, jax_arr: object, device: torch.device
    ) -> _JaxExportTensor:
        out = torch.Tensor._make_subclass(_JaxExportTensor, meta, require_grad=False)
        out._array = jax_arr
        out._declared_device = device  # pyrefly: ignore[read-only]
        out._view_parent = None
        out._view_index = None
        out._view_permutation = None
        return out

    @property
    def _jax_arr(self) -> object:
        # The launcher can write the base or a sibling after this view
        # was constructed. Always read the owner's current array.
        if self._view_parent is None:
            return self._array
        if self._view_index is not None:
            return cast("Any", self._view_parent._jax_arr)[self._view_index]
        if self._view_permutation is not None:
            return cast("Any", self._view_parent._jax_arr).transpose(
                self._view_permutation
            )
        return _jax_view(self._view_parent._jax_arr, self)

    def _replace_jax_array(self, jax_arr: object) -> None:
        """Replace this view and propagate the update to its source adapter."""
        parent = self._view_parent
        if parent is None:
            self._array = jax_arr
            return
        if self._view_index is not None:
            if parent._is_expanded():
                self._write_expanded_selection(jax_arr)
                return
            base = cast("Any", parent._jax_arr)
            parent._replace_jax_array(base.at[self._view_index].set(jax_arr))
            return
        if (axes := self._view_permutation) is not None:
            inverse = tuple(axes.index(i) for i in range(len(axes)))
            parent._replace_jax_array(cast("Any", jax_arr).transpose(inverse))
            return
        parent._replace_jax_array(_jax_view(jax_arr, parent))

    def _is_expanded(self) -> bool:
        return any(
            size > 1 and stride == 0
            for size, stride in zip(self.shape, self.stride(), strict=True)
        )

    def _storage_window(self, start: int, end: int) -> torch.Tensor:
        # JAX arrays carry the logical values of a dense Torch factory
        # result. Restore physical order before flattening the allocation.
        owner = self
        while owner._view_parent is not None:
            owner = owner._view_parent
        if not owner.is_contiguous():
            axes = sorted(range(owner.ndim), key=owner.stride, reverse=True)
            owner = owner.permute(axes)
        flat = owner.view(-1)
        if self.element_size() > owner.element_size():
            # Only the selected range must contain complete wider words.
            ratio = self.element_size() // owner.element_size()
            return flat[start * ratio : end * ratio].view(self.dtype)
        return flat.view(self.dtype)[start:end]

    def _write_expanded_selection(self, value: object) -> None:
        """Map a selected row back to its source, bypassing the broadcast.

        A selection can remove the last zero stride. The launcher then
        writes that selection directly. Updating a materialized broadcast
        would leave its other rows stale, with no inverse reshape.
        """
        import jax.numpy as jnp

        path: list[_JaxExportTensor] = [self]
        owner = self._view_parent
        assert owner is not None
        while owner._is_expanded():
            path.append(owner)
            owner = owner._view_parent
            assert owner is not None

        source = cast("Any", owner._jax_arr)
        updated = cast("Any", value).reshape(-1)
        if (
            self.nbytes == owner.nbytes
            and self.is_contiguous()
            and owner.is_contiguous()
        ):
            # Selecting one complete row of a broadcast is just a view.
            owner._replace_jax_array(updated.view(source.dtype).reshape(owner.shape))
            return

        # Apply the same views to the owner's flat positions. Count in
        # units of the smallest dtype so a bitcast can split or join words.
        word = min([owner, *path], key=lambda t: t.element_size())
        dtype = _build_dtype_maps()[0][word.dtype]
        base = source.reshape(-1).view(dtype)
        positions = jnp.arange(base.size).reshape(
            (*owner.shape, owner.element_size() // word.element_size())
        )
        for view in reversed(path):
            if view._view_index is not None:
                positions = positions[(*view._view_index, slice(None))]
            elif (axes := view._view_permutation) is not None:
                # The trailing axis indexes words within an element.
                positions = positions.transpose((*axes, len(axes)))
            else:
                shape = (*view.shape, view.element_size() // word.element_size())
                if positions.size == view.numel() * shape[-1]:
                    positions = positions.reshape(shape)
                else:
                    positions = jnp.broadcast_to(positions, shape)
        result = base.at[positions.reshape(-1)].set(updated.view(dtype))
        owner._replace_jax_array(result.view(source.dtype).reshape(owner.shape))

    @property
    def device(self) -> torch.device:  # pyrefly: ignore[bad-override]
        # Helion's ``_find_device``/specialization machinery reads this to
        # decide which backend to compile for; the real meta storage
        # would otherwise route compilation through the meta device.
        return self._declared_device

    @classmethod
    def __torch_function__(
        cls,
        func: object,
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        if kwargs is None:
            kwargs = {}

        if func is torch.Tensor.__getitem__:
            t, index = args
            assert isinstance(t, _JaxExportTensor)
            parts = index if isinstance(index, tuple) else (index,)
            if all(
                isinstance(i, slice) or type(i) is int or i is None or i is Ellipsis
                for i in parts
            ):
                array = cast("Any", t._jax_arr)[parts]
                # Preserve strides and storage offset. A later reshape
                # might have to copy this particular slice.
                with torch._C.DisableTorchFunctionSubclass():
                    meta = t[cast("Any", parts)]
                out = cls._from_meta(meta, array, t._declared_device)
                out._view_parent = t
                out._view_index = parts
                return out
        if func in _PARTITION_OPS:
            # Let Torch choose the number and sizes of the pieces (even
            # for uneven chunks). Each piece is a live indexed view.
            t = args[0] if args else kwargs["input"]
            assert isinstance(t, _JaxExportTensor)
            with torch._C.DisableTorchFunctionSubclass():
                pieces = cast("Callable[..., tuple[torch.Tensor, ...]]", func)(
                    *args, **kwargs
                )
            unbind = func in (torch.unbind, torch.Tensor.unbind)
            pos = 1 if unbind else 2
            dim = cast("int", args[pos] if len(args) > pos else kwargs.get("dim", 0))
            prefix = (slice(None),) * (dim % t.ndim)
            start = 0
            results = []
            for piece in pieces:
                end = start + (1 if unbind else piece.size(dim))
                index = start if unbind else slice(start, end)
                out = cls._from_meta(piece, None, t._declared_device)
                out._view_parent = t
                out._view_index = (*prefix, index)
                results.append(out)
                start = end
            return tuple(results)
        if func in _PERMUTATION_OPS:
            t = args[0] if args else kwargs["input"]
            assert isinstance(t, _JaxExportTensor)
            with torch._C.DisableTorchFunctionSubclass():
                meta = cast("Callable[..., torch.Tensor]", func)(*args, **kwargs)
                axes = _permutation_axes(t, meta)
            out = cls._from_meta(meta, None, t._declared_device)
            out._view_parent = t
            out._view_permutation = axes
            return out
        if func is torch.Tensor.item:
            import jax

            t = args[0]
            assert isinstance(t, _JaxExportTensor)
            if isinstance(t._jax_arr, jax.core.Tracer):
                raise NotImplementedError(
                    "jax.jit(kernel.jax_fn) requires a concrete root loop bound. "
                    "Pass a static integer or call kernel.jax_fn outside jax.jit."
                )
            return cast("Any", t._jax_arr).item()

        # Keep the same view-or-copy decision as the host binding, for
        # both tensor methods and imported Torch functions.
        if func in (
            torch.Tensor.reshape,
            torch.Tensor.reshape_as,
            torch.Tensor.view,
            torch.Tensor.expand,
            torch.Tensor.expand_as,
            torch.Tensor.broadcast_to,
            torch.broadcast_to,
            torch.Tensor.flatten,
            torch.Tensor.contiguous,
            torch.reshape,
            torch.flatten,
        ):
            t = args[0] if args else kwargs["input"]
            assert isinstance(t, _JaxExportTensor)
            with torch._C.DisableTorchFunctionSubclass():
                meta = cast("Callable[..., torch.Tensor]", func)(*args, **kwargs)
                aliases = meta.untyped_storage() is t.untyped_storage()
            new_jax = _jax_view(t._jax_arr, meta)
            out = cls._from_meta(meta, new_jax, t._declared_device)
            if aliases:
                out._view_parent = t
            return out

        # Mirror explicit host-side padding on the JAX array. Launcher
        # padding runs separately on raw arrays in _pallas_jax_call.
        if func is torch.nn.functional.pad:
            t = args[0]
            assert isinstance(t, _JaxExportTensor)
            pad_widths = args[1] if len(args) > 1 else kwargs["pad"]
            mode = kwargs.get("mode", "constant")
            value = kwargs.get("value")
            import jax.numpy as jnp

            # ``F.pad`` walks dims back-to-front in pairs of
            # (left_pad, right_pad).  ``jnp.pad`` takes a list of
            # ``(before, after)`` pairs in dim order — invert.
            pairs: list[tuple[int, int]] = [(0, 0)] * t.ndim
            n_pairs = len(pad_widths) // 2  # type: ignore[arg-type]
            for i in range(n_pairs):
                left = int(pad_widths[2 * i])  # type: ignore[index]
                right = int(pad_widths[2 * i + 1])  # type: ignore[index]
                pairs[t.ndim - 1 - i] = (left, right)
            assert mode == "constant", (
                f"_JaxExportTensor only supports F.pad mode='constant', got {mode!r}"
            )
            new_jax = jnp.pad(
                t._jax_arr,  # type: ignore[arg-type]
                pairs,
                mode="constant",
                constant_values=0 if value is None else value,
            )
            return cls.from_jax(new_jax, device=t._declared_device)

        # Catch-all: any op the wrapper might invoke that we haven't
        # special-cased above.  Shape-only ops (``.size()``, ``.shape``,
        # ``.ndim``, ``.dim()``) work on the meta storage; ops that
        # need real data raise from torch's meta backend.  If a new
        # tensor-returning op appears here whose result the wrapper
        # later passes back into the kernel, it must be added to the
        # intercept list above so the JAX side stays in sync.
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)  # type: ignore[operator]


class _JaxFactories(torch.overrides.TorchFunctionMode):
    """Give local allocations the same writeback owner as JAX arguments.

    A factory such as torch.full(..., device=x.device) has no tensor
    argument to dispatch on. Intercept factories during wrapper execution
    only, using Torch's meta result for dtype inference and shape checking.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        if (
            func
            not in (
                torch.empty,
                torch.zeros,
                torch.ones,
                torch.full,
                torch.empty_like,
                torch.zeros_like,
                torch.ones_like,
                torch.full_like,
                torch.Tensor.new_empty,
                torch.Tensor.new_zeros,
                torch.Tensor.new_ones,
                torch.Tensor.new_full,
            )
            or kwargs.get("out") is not None
        ):
            return func(*args, **kwargs)
        with torch._C.DisableTorchFunctionSubclass():
            meta = func(*args, **{**kwargs, "device": "meta"})
        if kwargs.get("device") in ("meta", torch.device("meta")):
            # Output-only descriptors can be cached across traces. Never
            # put a tracer in the cache.
            return meta
        import jax.numpy as jnp

        if func in (torch.full, torch.full_like, torch.Tensor.new_full):
            value = kwargs["fill_value"] if "fill_value" in kwargs else args[-1]
        else:
            value = int(func in (torch.ones, torch.ones_like, torch.Tensor.new_ones))
        torch_to_jnp, _ = _build_dtype_maps()
        array = jnp.full(
            tuple(meta.shape), value, dtype=cast("Any", torch_to_jnp[meta.dtype])
        )
        return _JaxExportTensor._from_meta(meta, array, self.device)


def _unwrap_jax(obj: object) -> object:
    """Recursively unwrap ``_JaxExportTensor`` instances to JAX arrays."""
    if isinstance(obj, _JaxExportTensor):
        return obj._jax_arr
    if isinstance(obj, tuple):
        return tuple(_unwrap_jax(x) for x in obj)
    if isinstance(obj, list):
        return [_unwrap_jax(x) for x in obj]
    return obj


def _device_for_jax_export() -> torch.device:
    """Pick the torch device used to drive Helion compilation in jax_fn.

    Helion's specialization key includes the input device type.  For
    the JAX-export path we don't actually run any torch ops on real
    storage, so we just need a device that lines up with the active
    backend.  Prefer ``tpu`` when ``torch_tpu`` is loaded; otherwise
    fall back to CPU (this matches the interpret-mode test
    environment).
    """
    if hasattr(torch, "tpu"):
        try:
            if torch.accelerator.is_available():
                return torch.device("tpu", 0)
        except Exception:
            pass
    return torch.device("cpu")


def _tensor_arg_to_jax(arg: object) -> object:
    """Return the JAX array for a kernel tensor argument.

    Most tensor args are ``_JaxExportTensor`` adapters carrying the caller's JAX
    array. Helion can also lift Python scalar constants used in the kernel body
    (e.g. an epsilon threshold or a ``-inf`` mask fill) into ``torch.tensor([...])``
    device constants in the generated host wrapper; those arrive as plain torch
    tensors (not adapters), so materialize them as JAX arrays here.
    """
    if isinstance(arg, _JaxExportTensor):
        return arg._jax_arr
    if isinstance(arg, torch.Tensor):
        import jax.numpy as jnp

        if arg.device.type == "meta":
            torch_to_jnp, _ = _build_dtype_maps()
            return jnp.empty(
                tuple(int(size) for size in arg.shape),
                dtype=cast("Any", torch_to_jnp[arg.dtype]),
            )
        return jnp.asarray(arg.detach().cpu().numpy())
    return arg


def default_pallas_jax_launcher(
    pallas_kernel: object,
    grid: tuple[int, ...],
    *args: object,
    _output_indices: list[int] | None = None,
    _inplace_indices: list[int] | None = None,
    _block_spec_info: _BlockSpecInfo | None = None,
    _scratch_shapes: list[object] | None = None,
    _hbm_arg_indices: list[int] | None = None,
    _ds_pad_dims: list[tuple[int, int, int, int]] | None = None,
    _smem_arg_indices: list[int] | None = None,
    _pallas_interpret: bool | None = None,
    _collective_id: int | None = None,
    _use_low_level_scheduler: bool = False,
    _grid_scalar_prefetch_arg_indices: list[int] | None = None,
    _uses_remote_copy: bool = False,
    _overflow_check: Callable[[int], None] | None = None,
    **kwargs: object,
) -> object:
    """Pallas launcher used when running a Helion kernel inside ``jax.jit``.

    Each tensor argument in ``args`` is a ``_JaxExportTensor`` whose
    underlying ``_jax_arr`` is either a concrete JAX array or a JAX
    tracer.  This launcher pulls the JAX side out, calls the shared
    ``_pallas_compile_jit_fn`` (or the compact-worklist variant when
    ``_compact_build_worklist`` or ``_compact_fill_worklist`` is present) to
    build a fresh ``pl.pallas_call``, invokes it on the JAX inputs, and re-wraps the
    output(s) as ``_JaxExportTensor`` so the Helion wrapper's trailing
    reshape/view operations stay traceable.
    """
    from ..settings import is_pallas_interpret
    from .launcher import _pallas_jax_call

    interpret = (
        _pallas_interpret if _pallas_interpret is not None else is_pallas_interpret()
    )

    output_indices = _output_indices if _output_indices is not None else []
    inplace_indices = set(_inplace_indices or [])

    device = next(
        (a._declared_device for a in args if isinstance(a, _JaxExportTensor)),
        _device_for_jax_export(),
    )

    # Unwrap the adapters to raw JAX arrays and drive the shared launch core.
    # The ``_JaxExportTensor`` adapter is only needed by the torch-flavored host
    # wrapper (reshape/empty_like/pad); ``_pallas_jax_call`` (the same path the
    # precompiled standalone uses) runs the duck-typed compile core + pl.kernel
    # jit_fn on raw JAX arrays.
    core_args = tuple(_tensor_arg_to_jax(a) for a in args)

    # Pallas requires a positive grid. An empty root leaves every
    # initialized output untouched, including a previous root's writes.
    if 0 in grid:
        values = [
            _JaxExportTensor.from_jax(core_args[i], device=device)
            for i in output_indices
            if i not in inplace_indices
        ]
        return values[0] if len(values) == 1 else tuple(values)

    # Compact-worklist kernels are discriminated by ``_compact_build_worklist``
    # or ``_compact_fill_worklist`` (emitted by codegen only for that lowering).
    # Resident caching note: on this jit path the window IS applied but the host
    # overflow guard is NOT run (the offsets are jit tracers, so a per-source
    # range > window C cannot be checked at trace time); the caller must ensure
    # every ordered range <= C.
    compact_build_worklist = kwargs.get("_compact_build_worklist")
    compact_fill_worklist = kwargs.get("_compact_fill_worklist")
    compact: dict[str, object] | None = None
    if compact_build_worklist is not None or compact_fill_worklist is not None:
        compact = {
            "build_worklist": compact_build_worklist,
            "fill_worklist": compact_fill_worklist,
            "upper": kwargs.get("_compact_upper", 0),
            "sublane": kwargs.get("_compact_sublane", 0),
            "buffer_counts": kwargs.get("_compact_buffer_counts"),
            "offset_arg_indices": kwargs.get("_compact_offset_arg_indices") or [],
            "metadata_fields": kwargs.get("_compact_metadata_fields") or [],
            "owner_ref_pos": kwargs.get("_compact_owner_ref_pos", 0),
            "num_scalar_prefetch": kwargs.get("_compact_num_scalar_prefetch", 0),
            "aligned_arg_indices": kwargs.get("_compact_aligned_arg_indices") or [],
            "tile_start_ref_pos": kwargs.get("_compact_tile_start_ref_pos", 1),
            "compact_block": kwargs.get("_compact_block", 1),
            "ordered_aligned_arg_indices": kwargs.get(
                "_compact_ordered_aligned_arg_indices"
            )
            or [],
            "range_start_ref_pos": kwargs.get("_compact_range_start_ref_pos", -1),
            "ordered_window": kwargs.get("_compact_ordered_window", 0),
        }

    output_results = _pallas_jax_call(
        pallas_kernel,
        grid,
        core_args,
        output_indices=output_indices,
        inplace_indices=_inplace_indices,
        block_spec_info=_block_spec_info,
        scratch_shapes=_scratch_shapes,
        hbm_arg_indices=_hbm_arg_indices,
        smem_arg_indices=_smem_arg_indices,
        collective_id=_collective_id,
        use_low_level_scheduler=_use_low_level_scheduler,
        grid_scalar_prefetch_arg_indices=_grid_scalar_prefetch_arg_indices,
        interpret=interpret,
        compact=compact,
        ds_pad_dims=_ds_pad_dims,
        return_all_outputs=True,
    )

    if _overflow_check is not None:
        import jax

        # JAX arrays are immutable. Unlike the Torch launcher we can
        # inspect the final output directly without isolating any writes.
        code = cast("Any", output_results[-1])[0]
        if isinstance(code, jax.core.Tracer):
            # An effectful callback survives jit even if all the caller's
            # data outputs are dead. It runs only for an actual error.
            jax.lax.cond(
                code != 0,
                lambda c: jax.experimental.io_callback(_overflow_check, None, c),
                lambda c: None,
                code,
            )
        else:
            _overflow_check(int(code))

    for output_result, arg_index in zip(output_results, output_indices, strict=True):
        if arg_index not in inplace_indices:
            continue
        adapter = args[arg_index]
        assert isinstance(adapter, _JaxExportTensor)
        adapter._replace_jax_array(output_result)

    returned_results = [
        output_result
        for output_result, arg_index in zip(output_results, output_indices, strict=True)
        if arg_index not in inplace_indices
    ]
    if not returned_results:
        returned_results = output_results
    if len(returned_results) == 1:
        return _JaxExportTensor.from_jax(returned_results[0], device=device)
    return tuple(_JaxExportTensor.from_jax(r, device=device) for r in returned_results)


def make_jax_fn(kernel: Kernel) -> Callable[..., Any]:
    """Build the callable returned by ``Kernel.jax_fn``.

    The returned callable can be invoked with JAX arrays / tracers
    inside ``jax.jit`` and returns JAX arrays.  Internally it drives
    the same Helion-generated wrapper that the torch-tensor launchers
    use; only the launcher kwarg changes. Multiple root loops launch
    in program order. A tensor-valued root bound needs a concrete array
    outside jit because the wrapper reads the grid count on the host.
    An out-of-range static integer expression in device control flow
    uses a status output. Under jit a reached overflow is reported by
    a JAX callback when the computation executes.
    Standalone source export requires a single launch and a grid that
    can be derived without reading tensor data.
    """

    def _runtime_call(*args: object) -> object:
        device = _device_for_jax_export()
        adapter_args: list[object] = []
        for a in args:
            if (
                hasattr(a, "shape")
                and hasattr(a, "dtype")
                and not isinstance(a, torch.Tensor)
            ):
                adapter_args.append(_JaxExportTensor.from_jax(a, device=device))
            else:
                adapter_args.append(a)

        # Compile the helion kernel for these (adapter) arg shapes.  We
        # go through the same Kernel.bind/compile path used by the
        # torch entrypoint so specialization, autotune, etc. all run
        # exactly once per shape signature — the adapter is a
        # torch.Tensor subclass so this just works.
        bound = kernel.bind(tuple(adapter_args))
        if bound._run is None:
            bound = kernel._binding_with_config(tuple(adapter_args))
        compiled = bound._run
        assert compiled is not None

        # ``default_pallas_jax_launcher`` picks the compile path from
        # the kwargs codegen already emits (``_scratch_shapes``,
        # ``_hbm_arg_indices``, ``_compact_build_worklist``); no
        # loop-type discriminator needed.
        def _launcher(
            pallas_kernel: object,
            grid: tuple[int, ...],
            *launch_args: object,
            **launch_kwargs: object,
        ) -> object:
            return default_pallas_jax_launcher(
                pallas_kernel,
                grid,
                *launch_args,
                **cast("dict[str, Any]", launch_kwargs),
            )

        with _JaxFactories(device):
            result = compiled(*adapter_args, _launcher=_launcher)
        return _unwrap_jax(result)

    return _runtime_call
