from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._compiler.source_location import SourceLocation


class Base(RuntimeError):
    def report(self) -> str:
        raise NotImplementedError


class _FixedMessage(Base):
    message = ""
    location_suffix = "\nWhile processing:\n{location}"

    def __init__(self, *args: object, **kwargs: object) -> None:
        from ._compiler.source_location import current_location

        self.location: SourceLocation = current_location()
        msg = self.__class__.message.format(*args, **kwargs)
        self.base_msg_len: int = len(msg)
        if self.location and "Original traceback:" not in msg:
            msg += self.location_suffix.format(location=self.location.format())
        super().__init__(msg)

    def __reduce__(self) -> tuple[object, ...]:
        # ``Exception`` pickles as ``type(self)(*self.args)``, which hands the
        # formatted message to an ``__init__`` that takes the fields of
        # ``message``: unpickling fails or formats the text again, and an
        # error raised in another process (the autotuner's benchmark worker)
        # loses its type. Rebuild it from its text and attributes instead:
        # ``location``, ``base_msg_len`` and what was noted on it, such as
        # the benchmark worker's job phase. As for any exception, its
        # ``__cause__``, ``__context__`` and traceback are not pickled.
        return _restore_fixed_message, (type(self), self.args), self.__dict__


def _restore_fixed_message(
    error_type: type[_FixedMessage], args: tuple[object, ...]
) -> _FixedMessage:
    """``error_type`` with ``args`` as its formatted text, without running
    its ``__init__`` (the unpickling of ``_FixedMessage.__reduce__``)."""
    error = RuntimeError.__new__(error_type)
    RuntimeError.__init__(error, *args)
    return error


class BaseError(_FixedMessage):
    message = "An error occurred."

    def report(self) -> str:
        return f"ERROR[{type(self).__name__}]: {self!s}"


class DuplicateStoreIndicesError(BaseError):
    """Raised when hl.store is called with duplicate indices in ref mode."""

    message = "{0}"


class NotInsideKernel(BaseError):
    message = (
        "Functions found in helion.language.* must be called from inside a kernel. "
        "Did you forget the @helion.kernel decorator?"
    )


class NamingConflict(BaseError):
    message = "The variable name {} is reserved in Helion and cannot be used."


class ClosuresNotSupported(BaseError):
    message = "A closure ({0!r}) was found in the kernel. Closures are not supported."


class AutotuneError(BaseError):
    message = "{0}"


class BackendImplementationMissing(BaseError):
    message = "Backend '{backend}' is missing required implementation: {detail}"

    def __init__(self, backend: str, detail: str) -> None:
        super().__init__(backend=backend, detail=detail)


class BackendUnsupported(BaseError):
    message = "Backend '{backend}' does not support: {detail}"

    def __init__(self, backend: str, detail: str) -> None:
        super().__init__(backend=backend, detail=detail)


class CacheAssertionError(BaseError):
    message = "Expected cache hit for kernel '{0}', but got cache miss. See stderr for diagnostic information."


class ClosureMutation(BaseError):
    message = "Closure mutation (of {0}) is not allowed in a function arg."


class GlobalMutation(BaseError):
    message = "Global mutation (of {0}) is not allowed in a function arg."


class LoopFunctionNotInFor(BaseError):
    message = "{0} must be called from a for loop, e.g. `for ... in {0}(...):"


class NestedDeviceLoopsConflict(BaseError):
    message = "Nested device loops must have distinct block sizes."


class DeviceLoopElseBlock(BaseError):
    message = "for...else block is not allowed in a {0} device loop."


class LoopDependencyError(BaseError):
    message = (
        "Loop dependency detected: '{0}' was written in a previous loop. "
        "If this dependency is intentional, insert hl.barrier() between the loops."
    )


class CrossRootDeviceValue(BaseError):
    message = (
        "Device value '{0}' cannot be carried between top-level loops. "
        "Materialize it in a tensor so the dependency can be scheduled."
    )


class CrossLoopSchedulingError(BaseError):
    message = "Cross-loop scheduling cannot safely lower dependency {0}."


class TopLevelStatementBetweenLoops(BaseError):
    message = "Statements cannot appear between top level loops."


class BarrierOnlyAllowedAtTopLevel(BaseError):
    message = "hl.barrier() is only supported between top level hl.tile/hl.grid loops."


class PdlPlacement(BaseError):
    message = (
        "PDL ops run on the host before the first top level device loop (entry) "
        "or after the last one (exit); hl.pdl_wait() only at entry, hl.prefetch_code() "
        "before a top level device loop, and at most one hl.pdl_launch_dependents() "
        "between device loops in a kernel. Top level loops before hl.pdl_wait() "
        "may only prefetch, and a loop must follow it."
    )


class PdlPreWaitLoop(PdlPlacement):
    message = (
        "A top level loop before hl.pdl_wait() runs before the wait, so it may "
        "only prefetch (hl.prefetch at indices from kernel arguments, constexprs "
        "and config values): {0}"
    )


class PdlStateWithoutWait(BaseError):
    message = (
        "A PDL launch with cross-loop state needs hl.pdl_wait() before the first "
        "loop: the state is written by the previous launch."
    )


class BarrierRequiresPersistent(BaseError):
    message = "hl.barrier() requires pid_type to be persistent (got '{0}')."


class NestedGridLoop(BaseError):
    message = "Grid loops must be at the top level of a function."


class RankMismatch(BaseError):
    message = "Expected ndim={expected_ndim}, but got ndim={actual_ndim}{shape_part}. You have {direction}."

    def __init__(
        self, expected_ndim: int, actual_ndim: int, shape_info: str = ""
    ) -> None:
        if actual_ndim > expected_ndim:
            direction = "too many indices"
        elif actual_ndim < expected_ndim:
            direction = "too few indices"
        else:
            direction = "indices that don't match expected structure"

        shape_part = f" ({shape_info})" if shape_info else ""

        super().__init__(
            expected_ndim=expected_ndim,
            actual_ndim=actual_ndim,
            shape_part=shape_part,
            direction=direction,
        )


class InvalidIndexingType(BaseError):
    message = "Expected tile/int/None/tensor/etc in tensor[...], got {0!s}."


class InvalidSliceStep(BaseError):
    message = "Slice step must be greater than zero, as in PyTorch indexing; got {0!s}."


class TensorSliceBound(BaseError):
    message = (
        "A slice bound inside a device loop must be an int (a literal, size, int "
        "argument or tile attribute), not the tensor value {0!s}; index with a "
        "tensor instead, e.g. ``x[tile, start + hl.arange(n)]``."
    )


class DotBatchDimensionMismatch(BaseError):
    message = (
        "hl.dot requires matching batch dimensions (or broadcasting with 1s), "
        "but got {lhs} from LHS tensor vs. {rhs} from RHS tensor."
    )


class IndexOffsetOutOfRangeForInt32(BaseError):
    message = (
        "Kernel index_dtype is {0}, but tensor indexing offsets exceed the int32 range. "
        "Use @helion.kernel(index_dtype=torch.int64) to enable larger offsets."
    )


class InputTensorNumelExceedsIndexType(BaseError):
    message = (
        "Kernel index_dtype is {index_dtype}, but input input tensor is too large to fit. "
        "Use @helion.kernel(index_dtype=torch.int64)."
    )


class DataDependentOutputShapeNotSupported(BaseError):
    message = (
        "{op_desc} produces a data-dependent output shape, which is not supported."
    )


class UnsupportedSplitOperation(BaseError):
    message = (
        "{op} is not supported in Helion device loops. "
        "For splitting the last dimension with size 2, use hl.split(). "
        "For other splitting operations, consider reshaping or using other hl.* operations."
    )


class RequiresTensorInAssignment(BaseError):
    message = "Expected tensor in right-hand side of assignment, got {0!s}."


class NotAllowedOnDevice(BaseError):
    message = "The statement {} is not allowed inside the `hl.tile` or `hl.grid` loop."


class HostTensorDirectUsage(BaseError):
    message = (
        "Direct use of host tensor '{0}' in op '{1}' not allowed inside the `hl.tile` or `hl.grid` loop. "
        "First load it using {0}[...] or hl.load({0}, ...)."
    )


class ShapeSpecializingCall(BaseError):
    message = "Call would force shape specialization, try `hl.specialize(x)` or `hl.constexpr`."


class ShapeSpecializingAllocation(BaseError):
    message = "Using a tensor size in a device allocation requires specialization. Use `hl.specialize` or `hl.constexpr` to specialize the size."


class SpecializeOnDevice(BaseError):
    message = "hl.specialize() must be called outside the `hl.tile` or `hl.grid` loop."


class SpecializeArgType(BaseError):
    message = "hl.specialize() must be called on a size or stride from an input tensor, got: {}"


class StackTensorcOnHost(BaseError):
    message = "StackTensor must be created inside the `hl.tile` or `hl.grid` loop."


class StackTensorDevPtrOnHost(BaseError):
    message = "StackTensor must be created from a dev_ptr tensor defined on device. Use `hl.load` to load a dev_ptrs tensor. "


class StackTensorDevPtrDtype(BaseError):
    message = (
        "StackTensor must be created from a dev_ptr tensor of dtype uint64. Got: {0!s}"
    )


class StackTensorExampleOnDevice(BaseError):
    message = "hl.stacktensor_like must be called with an example host tensor."


class FailedToUnpackTupleAssign(BaseError):
    message = "Failed to unpack values in tuple assignment. Expected a sequence of size {0}, got type: {1!s}."


class RegisterTunableArgTypes(BaseError):
    message = "Expected string literal and ConfigSpecFragment literal, got {0} and {1}."


class TunableTypeNotSupported(BaseError):
    message = "hl.register_tunable() only supports integer, float, and boolean types, got {0!s}."


class TunableSpecialized(BaseError):
    message = (
        "hl.register_tunable({0!r}) is evaluated at its hint {1} here{2}, so "
        "every config would compute with {1}: use the tunable in arithmetic and "
        "in helion helpers (helion.next_power_of_2, helion.cdiv) over config "
        "values only, called in the kernel with positional arguments, or size "
        "the dim with hl.register_block_size."
    )


class TunableNameConflict(BaseError):
    message = (
        "Tunable parameter with name {0!s} already exists. Please use a different name."
    )


class ConfigSpecFragmentWithSymInt(BaseError):
    message = "ConfigSpecFragment with SymInt arg is not supported. hl.constexpr or hl.specialize may be used to specialize the SymInt value."


class FailedToUnpackTile(BaseError):
    message = (
        "Failed to unpack a tile into a tuple assignment. "
        "Expected a sequence, but got a single tile. "
        "Did you mix up `hl.tile(x)` and `hl.tile([x])`?"
    )


class OverpackedTile(BaseError):
    message = (
        "Got a tile wrapped inside a container when indexing a tensor: {0!s}\n"
        "Did you mix up `hl.tile([x])` and `hl.tile(x)`?"
    )


class InvalidTileRange(BaseError):
    message = (
        "hl.tile() expects the begin of the range to be less than or equal to the end. "
        "Got begin={0!s}, end={1!s}."
    )


class AssignmentMultipleTargets(NotAllowedOnDevice):
    message = "Assignment with multiple targets (a=b=1) is not allowed inside the `hl.tile` or `hl.grid` loop."


class InvalidAssignment(NotAllowedOnDevice):
    message = "Assignment target must be Name or Subscript inside the `hl.tile` or `hl.grid` loop."


class NonTensorSubscriptAssign(BaseError):
    message = "Expected tensor in subscript assignment, got {0!s} and {1!s}."


class ShapeMismatch(BaseError):
    message = "Shape mismatch between {0!s} and {1!s}."


class DeviceAPIOnHost(BaseError):
    message = "{} is only allowed inside the `hl.tile` or `hl.grid` loop."


class StatementNotSupported(BaseError):
    message = "The statement {} is not supported."


class CantReadOnDevice(BaseError):
    message = "Cannot read {0!s} inside the `hl.tile` or `hl.grid` loop."


class BreakpointInDeviceLoopRequiresInterpret(BaseError):
    message = "breakpoint() inside an `hl.tile` or `hl.grid` loop requires TRITON_INTERPRET=1 or HELION_INTERPRET=1."


class IncompatibleInterpretModes(BaseError):
    message = "TRITON_INTERPRET=1 and HELION_INTERPRET=1 cannot be used together. Please use only one of these debug modes at a time."


class MissingEnableTile(BaseError):
    message = (
        "HELION_BACKEND=tileir requires the Triton TileIR driver to be active. "
        "Set ENABLE_TILE=1 before importing Triton:\n"
        "  export ENABLE_TILE=1"
    )


class CuteBackendUnavailable(BaseError):
    message = (
        "The 'cute' backend cannot run in this environment: {0}\n"
        "The cute backend requires nvidia-cutlass-dsl >= 4.8.1, the "
        "apache-tvm-ffi package, and CUDA >= 13."
    )


class UndefinedVariable(BaseError):
    message = "{} is not defined."


class InvalidDeviceForLoop(BaseError):
    message = "For loops on device must use `hl.tile` or `hl.grid`, got {0!s}."


class StarredArgsNotSupportedOnDevice(BaseError):
    message = "*/** args are not supported inside the `hl.tile` or `hl.grid` loop."


class IncorrectTileUsage(BaseError):
    message = "Tiles can only be used in tensor indexing (`x[tile]`) or in `hl.*` ops (e.g. `hl.zeros(tile)`), used in {}"


class InvalidJaggedTileUsage(BaseError):
    message = "Invalid usage of hl.jagged_tile: {}"


class TileOfTile(BaseError):
    message = "Expected size arg to `hl.tile` got `Tile`, consider using `hl.tile(other_tile.begin, other_tile.end)`."


class TracedArgNotSupported(BaseError):
    message = "{!s} is not supported as an arg to traced functions."


class NotEnoughConfigs(BaseError):
    message = "FiniteSearch requires at least two configs, but got {0}."


class NoConfigFound(BaseError):
    message = "No working config found from autotuning{0}"

    def __init__(self, detail: str = "") -> None:
        super().__init__(detail)


class ReductionOnNonTile(BaseError):
    message = "Reduction must be over a tile or reduction dimension, got {!s}"


class InvalidReductionDim(BaseError):
    message = "Reduction dim must be `int` or `[int]`, got {0!s}."


class MultipleReductionDims(BaseError):
    message = (
        "Only sum, mean, amax and amin over explicit, distinct dims can reduce "
        "multiple dims at once."
    )


class ReductionDimInvalidForShape(BaseError):
    message = "Reduction dim {0} is invalid for shape {1!s}."


class CantCombineTypesInControlFlow(BaseError):
    message = "Cannot combine types for {0!r} in control flow: {1} and {2}{hint}"

    def __init__(self, name: object, lhs: object, rhs: object, hint: str = "") -> None:
        super().__init__(name, lhs, rhs, hint=f"\nHint: {hint}" if hint else "")


class ErrorCompilingKernel(BaseError):
    message = "{0} errors and {1} warnings occurred (see above)"


class NoTensorArgs(BaseError):
    message = "Kernel took no tensor or device args, unclear what device to use."


class CuteSassCheckFailed(BaseError):
    message = (
        "The SASS check {1} refused kernel {0!r}: {2}. "
        "The kernel never launched; the autotuner drops the config (plain "
        "packets are unaffected)."
    )


class _WrapException(BaseError):
    message = "{name}: {msg}"

    def __init__(self, e: Exception, note: str = "") -> None:
        super().__init__(name=type(e).__name__, msg=f"{e}{note}")


class InvalidConfig(BaseError):
    message = "{}"


class UnsupportedIndexRemapping(BaseError):
    message = (
        "{op} reads its input at other positions than it writes (inductor "
        "index {index}), which Helion device loops do not support: element-wise "
        "ops are lowered position by position. Index the loaded tensor instead "
        "(for example load at reversed indices in place of torch.flip)."
    )


class UnsupportedSplitConfiguration(BaseError):
    message = "{op} in Helion device loops requires {requirement}."


class InductorLoweringError(BaseError):
    message = "{}"


class DecoratorAfterHelionKernelDecorator(BaseError):
    message = "Decorators after helion kernel decorator are not allowed."


class InternalError(_WrapException):
    pass


class TorchOpTracingError(_WrapException):
    pass


class TritonError(BaseError):
    message = """\
Error from Triton code:
{code}

Error running generated Triton program:
{error}
{decorator}
Set autotune_ignore_errors=True or HELION_AUTOTUNE_IGNORE_ERRORS=1 to ignore Triton errors in autotuning."""


class TritonUnrecoverableRuntimeError(BaseError):
    message = """\
An unrecoverable device-side error occurred while running a candidate in the autotuning process: {reason}.
The error is sticky: the CUDA context is poisoned and tuning cannot continue.
{decorator}
Original error: {error}
Candidates run in this process, not in the killable benchmark worker that would have isolated the fault, because {isolation}."""


class BaseWarning(_FixedMessage):
    message = "A warning occurred."

    def report(self) -> str:
        return f"WARNING[{type(self).__name__}]: {self!s}"


class BlockPtrIndexingUnavailable(BaseWarning):
    message = (
        "indexing='block_ptr' was requested, but this backend has no block pointers "
        "(the gluon backend, or Triton >= 3.9); using pointer indexing instead."
    )


class TritonOptionUnavailable(BaseWarning):
    message = (
        "The config asks for the Triton option {0!r}, which this Triton build "
        "does not accept; the kernel runs without it."
    )


class ConfigRequestDropped(BaseWarning):
    message = "The config asks for {0}, which this kernel drops: {1}."


class RemoteReadWithoutProducer(BaseWarning):
    message = (
        "{0} reads another rank's copy of an allocation that no root of this "
        "kernel stores ({1}): nothing orders the read after that rank's write, so "
        "it may see the data before the write lands or after the next launch "
        "overwrote it. Store the data in an earlier root of this kernel, e.g. a "
        "publish root, or synchronize the ranks before the launch."
    )


class HostCallDropsTensorDescriptors(BaseWarning):
    message = (
        "The host code calls Python at {0} that Helion cannot see into: the call "
        "may change any tensor, so {1} cannot use a tensor descriptor (TMA). Move "
        "the call to the caller, or pass its result as an argument."
    )


class TensorOperationInWrapper(BaseWarning):
    message = (
        "A tensor operation outside of the `hl.tile` or `hl.grid` loop will not be fused "
        "in the generated kernel.\n"
        "Use @helion.kernel(ignore_warnings=[helion.exc.TensorOperationInWrapper]) to suppress this warning.\n"
        "If this is not a tensor operation, please report this as a bug."
    )


class ProcessGroupNameNotFound(BaseWarning):
    message = "No process group name argument found in kernel arguments. Default to use dist.group.WORLD.group_name. This may not be the correct behavior espectially in multi-dimension parallelism. Use hl.ProcessGroupName to annotate the argument for process group name to fix the warning."


class TensorOperationsInHostCall(TensorOperationInWrapper):
    message = (
        "A tensor operation outside of the `hl.tile` or `hl.grid` loop will not be fused "
        "in the generated kernel: {}"
    )


class WrongDevice(BaseWarning):
    message = "Operation {0} returned a tensor on {1} device, but the kernel is on {2} device."


class BlockSizeIgnoredInInterpretMode(BaseWarning):
    message = "block_size is specified to be {0}, but in interpret mode, the full dimension size is always used."


class FastMathUnused(BaseWarning):
    message = (
        "This kernel computes {0}, which the fast_math setting lowers to faster "
        "approximate forms (div.approx fp32 division, ex2.approx exponentials, on "
        "CuTe also div.approx reciprocal and approximate erf, rsqrt, sqrt, log, "
        "log2, sin, cos and tanh, and on Triton approximate sigmoid, max/min "
        "without NaN propagation and, under reduction_fusion, a looped max and its "
        "exp-sum in one online-softmax loop) that typically change results by a few "
        "ulp, flush denormals or drop NaNs; without it the more accurate forms are "
        "used (fp32 division is then within 2 ulp). If the kernel's consumers "
        "tolerate that, set @helion.kernel(fast_math=True) or HELION_FAST_MATH=1. "
        "Silence with ignore_warnings=[helion.exc.FastMathUnused]."
    )


class NestedTileUnderGridCollapse(BaseWarning):
    message = (
        "An `hl.tile` loop nested under a root `hl.grid` loop collapses to a "
        "sequential in-kernel loop: the launch grid does not cover all "
        "`hl.tile` iterations, and the tile iterations it misses run serially "
        "inside each program. This forfeits parallelism when the grid "
        "launches few programs that each run many tile iterations. If the "
        "tile iterations are independent, flattening the iteration space "
        "into one top-level `hl.tile` carrying the group axis as a size-one "
        "dimension recovers it — at the cost of a mask on partially-filled "
        "groups and a retune of the merged dimensions: `hl.tile([num_groups, "
        "capacity, N], block_size=[1, None, None])` with the group index "
        "from `tile_g.begin` (see examples/flex_attention.py, "
        "examples/paged_attention.py, and examples/grouped_gemm_capacity.py "
        "with its guide in docs/grouped_gemm_capacity.md). Silence with "
        "ignore_warnings=[helion.exc.NestedTileUnderGridCollapse]."
    )


class OversizedThreadTensor(BaseWarning):
    message = (
        "A tensor of shape {0} holds {1} elements in each of {2} threads, more "
        "than {3}: its registers spill, and LLVM and ptxas can take minutes to "
        "compile the kernel's unrolled code. Loop over a smaller block of the "
        "axis, or raise num_warps. Silence with "
        "ignore_warnings=[helion.exc.OversizedThreadTensor]."
    )


class LaunchShapeMismatch(BaseWarning):
    message = (
        "The structural launch shape {0} disagrees with the launch block {1} "
        "derived from the kernel text (CuTe launch-shape check mode)."
    )


class TiledKMatmulAccumulationWarning(BaseWarning):
    message = (
        "Detected one of the following usage patterns inside a Helion device loop:\n"
        "- `acc += lhs @ rhs`\n"
        "- `acc += torch.matmul(lhs, rhs)`\n"
        "- `acc += torch.mm(lhs, rhs)`\n"
        "- `acc += torch.bmm(lhs, rhs)`\n"
        "- `acc += hl.dot(lhs, rhs)`\n"
        "For accurate numerics, please use one of:\n"
        "- `torch.addmm(acc, ...)`\n"
        "- `torch.baddbmm(acc, ...)`\n"
        "- `hl.dot(acc=...)`\n"
        "to accumulate across tiled-K iterations of a matmul operation."
    )


class NoAOTHeuristicWarning(BaseWarning):
    message = (
        "No AOT heuristic found for kernel '{0}'. Using default config. "
        "Use `python -m helion.autotuner.aot_runner` to generate tuned configs."
    )


class AutotuningDisallowedInEnvironment(BaseError):
    message = "Autotuning is disabled {0}, please provide a config to @helion.kernel via the config= argument."


class UnsupportedPythonType(BaseError):
    message = "{0} is not supported in Helion kernels"


class TypeInferenceError(BaseError):
    message = "{0}"


class ControlFlowTensorMismatch(BaseError):
    message = (
        "Tensor mismatch in control flow for variable '{var}': {details}\n"
        "Hint: ensure the same tensor rank/shape/dtype/device for this variable across branches/iterations."
    )


class NotAllowedInHelperFunction(BaseError):
    message = "This operation is not allowed inside helper functions. It requires kernel context."


class CannotModifyHostVariableOnDevice(BaseError):
    message = "Cannot modify host variable '{0}' inside `hl.tile` or `hl.grid` loop without subscript assignment. Use '{0}[tile] = ...' or '{0}[:] = ...' instead."


class AtomicOnDeviceTensor(BaseError):
    message = (
        "hl.{0}() target must be host-allocated tensor (i.e. allocated outside of hl.tile or hl.grid loop). "
        "Tensors created inside device loops do not have an addressable pointer for atomics."
    )


class CannotReadDeviceVariableOnHost(BaseError):
    message = "Cannot read variable '{0}' defined inside `hl.tile` or `hl.grid` loop from host code."


class DeviceTensorSubscriptAssignmentNotAllowed(BaseError):
    message = "Cannot assign to subscript of device tensor '{0}'."


class InvalidSequenceSubscription(BaseError):
    message = "Cannot subscript a sequence with non constant indices. Got '{0!s}'. "


class InvalidAPIUsage(BaseError):
    message = "Invalid usage of Helion API: {0}"


class GraphModuleUnsupportedOps(BaseError):
    message = "GraphModule contains unsupported operations: {0}. Only pure computation graphs are supported (no load_attr or call_module ops)."


class RefEagerModeCodePrintError(BaseError):
    message = "No generated code to print out if ref eager mode is enabled."


class NoDeviceLoopsInKernel(BaseError):
    message = (
        "Kernel contains no device loops. Add an hl.tile(...) or hl.grid(...) loop "
        "around your device computations."
    )


class NestedKernelCallsNotSupported(BaseError):
    message = (
        "Calling a Helion kernel from within another Helion kernel is not supported. "
        "Helion kernels can only be called from outside of @helion.kernel functions. "
        "If you need to share code between kernels, consider extracting the shared logic "
        "into a regular Python function that can be called from within both kernels."
    )


class EmptyDeviceLoopAfterDCE(BaseError):
    message = (
        "Device loop is empty after dead-code elimination. "
        "The kernel contains no operations that affect the output."
    )


class AutodiffKernelNotCalled(BaseError):
    message = (
        "Kernel must be called at least once before computing backward. "
        "Call the kernel with example inputs first."
    )


class AutodiffNotSupported(BaseError):
    message = (
        "helion.backward() does not support this kernel: {0}. "
        "Only single tile loop kernels with elementwise ops are supported."
    )


class InconsistantConfigsAcrossRanks(BaseError):
    message = "Different ranks get different hl.Configs"
