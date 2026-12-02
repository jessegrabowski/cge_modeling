from collections.abc import Sequence
from typing import cast

import pytensor.tensor as pt

from pytensor.compile import Function
from pytensor.compile.mode import Mode
from pytensor.graph import rewrite_graph
from pytensor.graph.replace import vectorize_graph
from pytensor.xtensor.type import XTensorVariable

from cge_modeling.compile.cache import compile_pytensor_function


def compile_batched_deterministics(
    expressions: Sequence[XTensorVariable],
    inputs: Sequence[pt.TensorVariable],
    mode: str | Mode | None = None,
) -> Function:
    """
    Compile ``expressions`` into one function that evaluates them at a batch of model states in a single call.

    Parameters
    ----------
    expressions : sequence of XTensorVariable
        Deterministic expressions built from the model objects behind ``inputs``.
    inputs : sequence of TensorVariable
        The tensor behind each model variable and parameter.
    mode : str or Mode, optional
        PyTensor compile mode. Default is PyTensor's default mode.

    Returns
    -------
    f_deterministics : Function
        Takes one array per input with a leading batch axis, and returns one array per expression with the same
        leading batch axis.
    """
    outputs = [
        cast(pt.TensorVariable, rewrite_graph(expression.values, include=("lower_xtensor",)))
        for expression in expressions
    ]
    batched_inputs = [
        pt.tensor(name=tensor.name, shape=(None, *tensor.type.shape), dtype=tensor.type.dtype)
        for tensor in inputs
    ]
    batched_outputs = cast(
        list[pt.TensorVariable],
        vectorize_graph(outputs=outputs, replace=dict(zip(inputs, batched_inputs, strict=True))),
    )
    n_states = batched_inputs[0].shape[0]
    batched_outputs = [
        batched
        if batched.ndim > output.ndim
        else pt.broadcast_to(batched, (n_states, *batched.shape))
        for output, batched in zip(outputs, batched_outputs, strict=True)
    ]

    return compile_pytensor_function(
        inputs=batched_inputs, outputs=batched_outputs, mode=mode, on_unused_input="ignore"
    )
