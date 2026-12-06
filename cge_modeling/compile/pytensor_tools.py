import logging

from collections.abc import Sequence
from typing import cast

import numpy as np
import pytensor

from pytensor import tensor as pt
from pytensor.compile import Function, Mode
from pytensor.gradient import pullback
from pytensor.graph import node_rewriter, rewrite_graph
from pytensor.graph.basic import Variable as GraphVariable
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting.basic import in2out
from pytensor.tensor.math import Prod
from pytensor.tensor.rewriting.basic import register_stabilize

from cge_modeling.compile.cache import compile_pytensor_function

_log = logging.getLogger(__name__)


@register_stabilize
@node_rewriter([Prod])
def prod_to_no_zero_prod(fgraph, node):
    """
    JAX doesn't support gradient computation in the case where there are zeros in the product. We're allowed to promise
    there will never be zeros, which should always be the case for CGE models. This rewrite makes this promse for any
    product Ops that are in the graph.

    Note that this only affects product reduction Ops, it's not the same as a multiplication.
    """
    if isinstance(node.op, Prod) and not node.op.no_zeros_in_input:
        (x,) = node.inputs
        new_op = Prod(
            axis=node.op.axis, dtype=node.op.dtype, acc_dtype=node.op.dtype, no_zeros_in_input=True
        )
        return [new_op(x)]


def rewrite_pregrad(graph: pt.TensorVariable) -> pt.TensorVariable:
    """Return ``graph`` with the canonicalize and stabilize rewrites applied, which are safe before differentiating."""
    # local_view_op strips gradient ops such as disconnected_grad, which would change the gradient they define.
    return cast(
        pt.TensorVariable,
        rewrite_graph(graph, include=("canonicalize", "stabilize"), exclude=("local_view_op",)),
    )


def flatten_equations(eqs: Sequence[pt.TensorLike]) -> pt.TensorVariable:
    """
    Flatten a list of pytensor vectors, each representing equations in a system of equations, into a single vector.

    Parameters
    ----------
    eqs: list[pytensor.tensor.TensorVariable]
        A list of pytensor vectors, each representing equations in a system of equations

    Returns
    -------
    flat_equations: pytensor.tensor.TensorVariable
        A single pytensor vector representing the equations in the system of equations

    Notes
    -----
    In the context of CGE modeling, each equation in the model can be thought of as a vector (or matrix) of equations,
    with each dimension corresponding to a single variable index. This perspective is useful for efficient vectorized
    computation of each "block" of the economic model. However, when solving for the equilibrium, we need to flatten
    these multidimensional expressions into a single vector to compute the Jacobian of the system. This function
    performs that flattening operation.
    """
    tensors = [pt.atleast_1d(pt.as_tensor_variable(eq)) for eq in eqs]
    expr_len = sum(int(np.prod(tensor.type.shape)) for tensor in tensors)
    flat_expr = pt.concatenate(
        [pt.cast(tensor, pytensor.config.floatX).ravel() for tensor in tensors],
        axis=-1,
    )
    flat_expr = pt.specify_shape(flat_expr, shape=(expr_len,))
    return flat_expr


def flat_tensor_to_ragged_list(tensor, shapes):
    out = []
    cursor = 0

    for shape in shapes:
        s = int(np.prod(shape))
        x = tensor[cursor : cursor + s].reshape(shape)
        out.append(x)
        cursor += s

    return out


def compile_with_packed_inputs(
    inputs: Sequence[pt.TensorVariable | tuple[str, Sequence[pt.TensorVariable]]],
    outputs: pt.TensorVariable | Sequence[pt.TensorVariable],
    mode: str | Mode | None = None,
    on_unused_input: str = "raise",
) -> Function:
    """
    Compile a function whose grouped inputs are each packed into one flat vector.

    Parameters
    ----------
    inputs: sequence of TensorVariable or tuple of (str, sequence of TensorVariable)
        Inputs of the compiled function, in order. A ``(name, parts)`` pair becomes a single flat vector input called
        ``name``, holding every element of ``parts`` raveled in C order and concatenated. A bare TensorVariable is
        passed through as its own input.
    outputs: TensorVariable or sequence of TensorVariable
        Outputs of the compiled function, as graphs of the unpacked parts.
    mode: str or Mode, optional
        PyTensor compile mode.
    on_unused_input: str
        Passed to :func:`~cge_modeling.compile.cache.compile_pytensor_function`. Defaults to ``"raise"``.

    Returns
    -------
    f: Function
        The compiled function.
    """
    function_inputs = []
    replacements: dict[GraphVariable, GraphVariable] = {}

    for item in inputs:
        if isinstance(item, tuple):
            name, parts = item
            shapes = [part.type.shape for part in parts]
            packed = pt.tensor(
                name,
                shape=(sum(int(np.prod(shape)) for shape in shapes),),
                dtype=pytensor.scalar.upcast(*(part.type.dtype for part in parts)),
            )
            replacements.update(zip(parts, pt.unpack(packed, packed_shapes=shapes), strict=True))
            function_inputs.append(packed)
        else:
            function_inputs.append(item)

    packed_outputs = graph_replace(outputs, replacements, strict=False)

    return compile_pytensor_function(
        inputs=function_inputs,
        outputs=packed_outputs,
        mode=mode,
        on_unused_input=on_unused_input,
    )


def pullback_vector(
    f: pt.TensorVariable, wrt: Sequence[pt.TensorVariable], cotangent: pt.TensorVariable
) -> pt.TensorVariable:
    """
    Compute ``cotangent`` times the Jacobian of ``f``, flattened and concatenated over ``wrt``.

    Product reductions in ``f`` are first marked free of zeros, as in :func:`pushforward`.

    Parameters
    ----------
    f : TensorVariable
        Vector output to differentiate.
    wrt : sequence of TensorVariable
        Inputs to differentiate with respect to.
    cotangent : TensorVariable
        Vector with the shape of ``f``.

    Returns
    -------
    vjp : TensorVariable
        Vector of length equal to the total size of ``wrt``, in the order of ``wrt``.
    """
    [output] = _with_zero_free_products([f])
    parts = pullback([output], list(wrt), [cotangent], return_disconnected="zero")
    return pt.concatenate([pt.atleast_1d(part).ravel() for part in parts])


def pushforward(
    f: Sequence[pt.TensorVariable],
    wrt: Sequence[pt.TensorVariable],
    tangents: Sequence[pt.TensorVariable],
) -> list[pt.TensorVariable]:
    """
    Compute the Jacobian of ``f`` times ``tangents`` as the gradient of a pullback with respect to its cotangents.

    The pullback of ``f`` is linear in the output cotangents, so differentiating its inner product with ``tangents``
    with respect to those cotangents gives the Jacobian-vector product. Writing the inner product as one scalar sums
    the terms of inputs that share a cotangent. Product reductions in ``f`` are first marked free of zeros, as
    :func:`prod_to_no_zero_prod` does at compile time, because the zero-handling pullback of ``Prod`` has no gradient.

    Parameters
    ----------
    f : sequence of TensorVariable
        Outputs to differentiate.
    wrt : sequence of TensorVariable
        Inputs to differentiate with respect to.
    tangents : sequence of TensorVariable
        One tangent per entry of ``wrt``, with its shape.

    Returns
    -------
    jvp : list of TensorVariable
        The Jacobian-vector product of each output.
    """
    outputs = _with_zero_free_products(f)
    cotangents = [output.zeros_like(dtype=pytensor.config.floatX) for output in outputs]
    input_cotangents = cast(
        list[pt.TensorVariable],
        pullback(outputs, list(wrt), cotangents, return_disconnected="zero"),
    )

    inner_product = pt.add(
        *(
            pt.sum(input_cotangent * tangent)
            for input_cotangent, tangent in zip(input_cotangents, tangents, strict=True)
        )
    )
    jvp = pullback(
        inner_product, cotangents, pt.ones_like(inner_product), disconnected_inputs="ignore"
    )
    return cast(list[pt.TensorVariable], list(cast(Sequence[pt.TensorVariable], jvp)))


def _with_zero_free_products(f: Sequence[pt.TensorVariable]) -> list[pt.TensorVariable]:
    """Return clones of ``f`` with product reductions marked free of zeros, so their pullbacks are differentiable."""
    return cast(
        list[pt.TensorVariable],
        rewrite_graph(list(f), include=(), custom_rewrite=in2out(prod_to_no_zero_prod), clone=True),
    )


def make_jacobian(
    system: pt.TensorVariable,
    x: Sequence[pt.TensorVariable],
    *,
    vectorize: bool,
) -> pt.TensorVariable:
    """
    Make a Jacobian matrix from a system of equations and a list of variables.

    Parameters
    ----------
    system: pytensor.tensor.TensorVariable
        A vector of equations
    x: list[pytensor.tensor.TensorVariable]
        A list of variables
    vectorize: bool
        Compute every row in one batched backward pass, which is much faster than a scan over the rows but holds one
        copy of each intermediate per equation in memory.

    Returns
    -------
    jac: pytensor.tensor.TensorVariable
        The Jacobian matrix of the system of equations with respect to the variables

    Notes
    -----
    The Jacobian of the system of equations is the matrix of partial derivatives of each equation with respect to each
    variable. The rows of the matrix correspond to the equations in the system, while the columns correspond to the
    variables. This function computes the Jacobian matrix from a vector of equations and a list of variables.
    """
    n_eq = system.type.shape[0]
    n_vars = int(np.sum([np.prod(var.type.shape) for var in x]))

    system = rewrite_pregrad(system)
    column_list = cast(
        Sequence[pt.TensorVariable],
        pytensor.gradient.jacobian(system, list(x), vectorize=vectorize),
    )

    jac = pt.concatenate(
        [pt.atleast_2d(column).reshape((n_eq, -1)) for column in column_list], axis=-1
    )
    jac = pt.specify_shape(jac, shape=(n_eq, n_vars))

    return jac
