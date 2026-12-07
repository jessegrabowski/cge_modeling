import hashlib

from collections import OrderedDict
from collections.abc import Callable, Sequence
from functools import _CacheInfo, lru_cache
from typing import Any

import numpy as np
import pytensor

from pytensor.compile import Function
from pytensor.compile.mode import Mode
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.basic import Variable
from pytensor.graph.fg import FrozenFunctionGraph
from pytensor.graph.traversal import graph_inputs


def compile_pytensor_function(
    inputs: Sequence[Variable],
    outputs: Variable | Sequence[Variable],
    mode: str | Mode | None = None,
    on_unused_input: str = "raise",
) -> Function:
    """
    Compile a graph with :func:`pytensor.function`, reusing an earlier compile of a structurally identical graph.

    Graphs are compared by structure, so a graph rebuilt from scratch hits the cache. Modes are compared by
    identity, as :class:`~pytensor.compile.mode.Mode` defines no equality.

    Parameters
    ----------
    inputs : sequence of Variable
        Inputs of the compiled function.
    outputs : Variable or sequence of Variable
        Outputs of the compiled function.
    mode : str or Mode, optional
        PyTensor compile mode.
    on_unused_input : str, optional
        Passed to :func:`pytensor.function`. Defaults to ``"raise"``.

    Returns
    -------
    f : Function
        The compiled function.

    Examples
    --------
    .. code-block:: python

        import pytensor.tensor as pt

        from cge_modeling.compile.cache import compile_cache_info, compile_pytensor_function

        x = pt.dscalar("x")
        f = compile_pytensor_function([x], x**2)

        x_again = pt.dscalar("x")
        assert compile_pytensor_function([x_again], x_again**2) is f
        print(compile_cache_info())
    """
    inputs = tuple(inputs)
    try:
        graph = _GraphKey(inputs, outputs)
    except ValueError:
        # A graph with a missing input has no key. pytensor.function raises a clearer error for it than the key does.
        return _compile(inputs, outputs, mode=mode, on_unused_input=on_unused_input)
    return _compile_cached(graph, mode=mode, on_unused_input=on_unused_input)


def cached_for_graph_and_data(
    inputs: Sequence[Variable],
    outputs: Variable | Sequence[Variable],
    data: np.ndarray,
    compute: Callable[[], Any],
) -> Any:
    """
    Return ``compute()``, reusing an earlier result for a structurally identical graph and equal ``data``.

    The cache holds as many results as the compiled function cache holds functions, drops the least recently used
    one beyond that, and is emptied by :func:`clear_compile_cache`.

    Parameters
    ----------
    inputs : sequence of Variable
        Inputs of the graph the result depends on.
    outputs : Variable or sequence of Variable
        Outputs of that graph.
    data : ndarray
        The values the result was computed for.
    compute : callable
        Computes the result when no earlier one matches.

    Returns
    -------
    result : Any
        The result of ``compute()`` for this graph and data.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        import pytensor.tensor as pt

        from cge_modeling.compile.cache import cached_for_graph_and_data

        x = pt.dvector("x")
        data = np.arange(3.0)
        total = cached_for_graph_and_data([x], x.sum(), data, compute=lambda: data.sum())
        x_again = pt.dvector("x")
        assert cached_for_graph_and_data([x_again], x_again.sum(), data, compute=lambda: None) == total
    """
    key = (
        _GraphKey(tuple(inputs), outputs),
        hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest(),
    )
    if key in _RESULTS:
        _RESULTS.move_to_end(key)
        return _RESULTS[key]
    result = _RESULTS[key] = compute()
    if len(_RESULTS) > _MAX_RESULTS:
        _RESULTS.popitem(last=False)
    return result


def clear_compile_cache() -> None:
    """
    Release all cached compiled functions, and the results :func:`cached_for_graph_and_data` holds.

    Examples
    --------
    .. code-block:: python

        from cge_modeling.compile.cache import clear_compile_cache, compile_cache_info

        clear_compile_cache()
        print(compile_cache_info().currsize)
    """
    _compile_cached.cache_clear()
    _RESULTS.clear()


def compile_cache_info() -> _CacheInfo:
    """
    Report the state of the compiled function cache.

    Returns
    -------
    info : CacheInfo
        Named tuple of cache statistics, with fields ``hits``, ``misses``, ``maxsize`` and ``currsize``.

    Examples
    --------
    .. code-block:: python

        from cge_modeling.compile.cache import compile_cache_info

        info = compile_cache_info()
        print(info.hits, info.misses)
    """
    return _compile_cached.cache_info()


class _GraphKey:
    """
    Carry a graph while comparing by its structure, so the compile cache can key on one argument.

    Two keys are equal when their graphs are structurally identical and they agree on the input names, on whether
    the caller asked for one output or a sequence, and on which shared variables the graph reads.
    """

    __slots__ = ("_identity", "inputs", "outputs")

    def __init__(
        self, inputs: tuple[Variable, ...], outputs: Variable | Sequence[Variable]
    ) -> None:
        self.inputs = inputs
        self.outputs = outputs
        is_sequence = not isinstance(outputs, Variable)
        output_list = [outputs] if isinstance(outputs, Variable) else list(outputs)
        # A shared variable is not listed as an input, so the frozen graph has to name it or it cannot be built.
        shared = tuple(
            root for root in graph_inputs(output_list) if isinstance(root, SharedVariable)
        )
        frozen = FrozenFunctionGraph.from_io(inputs + shared, output_list)
        # Freezing compares a shared variable by its type, so two holding different values look identical. The
        # compiled function reads one specific variable's storage, so they are compared by identity instead.
        self._identity = (frozen, tuple(variable.name for variable in inputs), is_sequence, shared)

    def __hash__(self) -> int:
        return hash(self._identity)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _GraphKey) and self._identity == other._identity


_MAX_RESULTS = 128
_RESULTS: OrderedDict[tuple["_GraphKey", str], Any] = OrderedDict()


@lru_cache(maxsize=_MAX_RESULTS)
def _compile_cached(graph: _GraphKey, mode: str | Mode | None, on_unused_input: str) -> Function:
    return _compile(graph.inputs, graph.outputs, mode=mode, on_unused_input=on_unused_input)


def _compile(
    inputs: tuple[Variable, ...],
    outputs: Variable | Sequence[Variable],
    mode: str | Mode | None,
    on_unused_input: str,
) -> Function:
    return pytensor.function(
        list(inputs),
        list(outputs) if isinstance(outputs, tuple) else outputs,
        mode=mode,
        on_unused_input=on_unused_input,
    )
