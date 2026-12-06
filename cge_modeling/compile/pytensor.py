import logging

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, cast

import numpy as np
import pytensor

from pytensor import tensor as pt
from pytensor.compile import Function
from pytensor.gradient import disconnected_grad
from pytensor.graph import rewrite_graph
from pytensor.graph.replace import graph_replace

from cge_modeling import CGEModel
from cge_modeling.compile.cache import compile_pytensor_function
from cge_modeling.compile.constants import CompiledFunctions, StepMethod
from cge_modeling.compile.path import (
    STEP_FUNCTIONS,
    follow_path_with_python_loop,
    path_tangent,
    symbolic_path,
)
from cge_modeling.compile.pytensor_tools import (
    compile_with_packed_inputs,
    flatten_equations,
    make_jacobian,
    rewrite_pregrad,
)
from cge_modeling.compile.sparse import (
    SparseJacobianLayout,
    SparseSolver,
    SuperLU,
    compile_sparse_path_tangent,
    compile_sparse_system_and_jacobian,
    compressed_jacobian,
    sparse_linear_solver,
)
from cge_modeling.compile.structure import model_structure

_log = logging.getLogger(__name__)


def xtensor_cge_primitives_to_pytensor(
    cge_model: CGEModel,
) -> tuple[pt.TensorVariable, list[pt.TensorVariable], list[pt.TensorVariable]]:
    """
    Collect the system and its inputs from a model built in a ``with`` block.

    Returns
    -------
    system: TensorVariable
        Every equation's residual, flattened in registration order and lowered from xtensor to tensor operations.
    variables: list of TensorVariable
        The tensor behind each model variable, in ``cge_model.variables`` order.
    parameters: list of TensorVariable
        The tensor behind each model parameter, in ``cge_model.parameters`` order.
    """
    variables = [cge_model[obj.name].owner.inputs[0] for obj in cge_model.variables]
    parameters = [cge_model[obj.name].owner.inputs[0] for obj in cge_model.parameters]

    residuals = [equation.residual.values for equation in cge_model._xtensor_equations.values()]
    system = cast(
        pt.TensorVariable, rewrite_graph(flatten_equations(residuals), include=("lower_xtensor",))
    )
    system.name = "equations"

    return system, variables, parameters


def system_with_data_input(
    cge_model: CGEModel,
) -> tuple[pt.TensorVariable, list[pt.TensorVariable], list[pt.TensorVariable], pt.TensorVariable]:
    """
    Collect the system as :func:`xtensor_cge_primitives_to_pytensor` does, with the model's data read from one input.

    Returns
    -------
    system, variables, parameters
        As :func:`xtensor_cge_primitives_to_pytensor` returns them.
    data : TensorVariable
        Flat vector input holding every datum that has values raveled in C order, in ``cge_model.data_names`` order,
        as :func:`data_values` packs them. Data declared without values stay inputs of their own, which compiling a
        model rejects when an equation reads one.
    """
    system, variables, parameters = xtensor_cge_primitives_to_pytensor(cge_model)
    constants = [cge_model.get(name) for name in _bound_data_names(cge_model)]
    shapes = [constant.type.shape for constant in constants]
    data = pt.vector("data", shape=(sum(int(np.prod(shape)) for shape in shapes),))
    if not constants:
        return system, variables, parameters, data
    parts = pt.unpack(data, packed_shapes=shapes)
    replacements = {
        constant: part.astype(constant.dtype)
        for constant, part in zip(constants, parts, strict=True)
    }
    system = cast(pt.TensorVariable, graph_replace(system, replacements, strict=False))
    return system, variables, parameters, data


def data_values(cge_model: CGEModel) -> np.ndarray:
    """Return the model's data packed as :func:`system_with_data_input` reads them."""
    names = _bound_data_names(cge_model)
    if not names:
        return np.zeros(0)
    return np.concatenate(
        [np.asarray(cge_model.get(name).data, dtype=np.float64).ravel() for name in names]
    )


def _bound_data_names(cge_model: CGEModel) -> list[str]:
    unbound = set(cge_model.unbound_data_names)
    return [name for name in cge_model.data_names if name not in unbound]


def pin_equations(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    *,
    pinned: pt.TensorVariable,
    positions: pt.TensorVariable,
) -> pt.TensorVariable:
    """
    Return ``system`` with each equation where ``pinned`` is True replaced by a pin on the unknown at ``positions``.

    A pin's residual is always zero and its Jacobian row is the indicator of its unknown, so every Newton step and
    path tangent leaves the unknown where it started.

    Parameters
    ----------
    system : TensorVariable
        Flat vector of model residuals.
    variables : list of TensorVariable
        Variables of the system, whose raveled concatenation ``x`` the entries of ``positions`` index.
    pinned : TensorVariable
        Boolean vector, one entry per equation, True where the equation is replaced.
    positions : TensorVariable
        Integer vector, one entry per equation, the position in ``x`` of the unknown each replaced equation pins.
    """
    held = pt.concatenate([variable.ravel() for variable in variables])[positions]
    return cast(pt.TensorVariable, pt.where(pinned, held - disconnected_grad(held), system))


class BoundFunction:
    """
    A compiled function whose trailing inputs always take the same values.

    Parameters
    ----------
    function : Function
        The compiled function.
    values : sequence of ndarray
        Values passed after the arguments of every call.
    """

    def __init__(self, function: Function, values: Sequence[np.ndarray]) -> None:
        self.function = function
        self.values = values

    def __call__(self, *args: Any) -> Any:
        return self.function(*args, *self.values)


def make_jvp(
    grad: pt.TensorVariable, x: list[pt.TensorVariable], p: pt.TensorVariable
) -> pt.TensorVariable:
    """
    Compute the jacobian-vector product between a system of equations and a vector of variables.

    Parameters
    ----------
    grad: pytensor.tensor.TensorVariable
        Vector of partial derivatives of a loss function with respect to input variables
    x: list[pytensor.tensor.TensorVariable]
        A list of variables
    p: pytensor.tensor.TensorVariable
        Flat vector where the JVP is evaluated, ordered like the raveled and concatenated ``x``.

    Returns
    -------
    jvp: pytensor.tensor.TensorVariable
        The jacobian-vector product of the original loss function
    """
    n_eq = grad.type.shape[0]
    grad = rewrite_pregrad(grad)

    jvp_chunks = cast(list[pt.TensorVariable], pt.grad(pt.sum(grad * p), x))
    jvp = pt.concatenate([chunk.ravel() for chunk in jvp_chunks], axis=-1)
    jvp = pt.specify_shape(jvp, shape=(n_eq,))

    return jvp


def compile_pytensor_jacobian_function(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    vectorize_jacobian: bool,
    structure_inputs: Sequence[pt.TensorVariable],
    mode: str | None = None,
) -> tuple[pt.TensorVariable, Function]:
    jac = make_jacobian(system, variables, vectorize=vectorize_jacobian)
    jac.name = "jacobian"

    # It's possible that certain variables/parameters don't influence the jacobian at all (for example if they
    # enter as additive constants in the equations). In this case, we still want to be able to pass them as
    # inputs, but they will be unused.
    f_jac = compile_with_packed_inputs(
        [("x", variables), ("theta", parameters), *structure_inputs],
        jac,
        mode=mode,
        on_unused_input="ignore",
    )

    return jac, f_jac


def compile_pytensor_error_function(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    structure_inputs: Sequence[pt.TensorVariable],
    mode: str | None = None,
) -> tuple[pt.TensorVariable, Function]:
    squared_loss = 0.5 * (system**2).sum()
    squared_loss.name = "squared_loss"
    squared_loss = rewrite_pregrad(squared_loss)

    f_loss = compile_with_packed_inputs(
        [("x", variables), ("theta", parameters), *structure_inputs],
        squared_loss,
        mode=mode,
        on_unused_input="ignore",
    )

    return squared_loss, f_loss


def compile_pytensor_gradient_function(
    loss: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    n_variables: int,
    structure_inputs: Sequence[pt.TensorVariable],
    mode: str | None = None,
) -> tuple[pt.TensorVariable, Function]:
    grad_parts = cast(list[pt.TensorVariable], pytensor.grad(loss, variables))
    grad = pt.specify_shape(
        pt.concatenate([pt.atleast_1d(part).ravel() for part in grad_parts]), n_variables
    )
    grad = rewrite_pregrad(grad)

    f_grad = compile_with_packed_inputs(
        [("x", variables), ("theta", parameters), *structure_inputs],
        grad,
        mode=mode,
        on_unused_input="ignore",
    )

    return grad, f_grad


def compile_pytensor_hess_function(
    grad: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    structure_inputs: Sequence[pt.TensorVariable],
    mode: str | None = None,
) -> tuple[pt.TensorVariable, Function]:
    # Vectorizing the gradient graph drops the static length of canonicalized Split pieces, so the result fails at
    # runtime (https://github.com/pymc-devs/pytensor/issues/2732). The Hessian keeps the scan over rows until then.
    hess = make_jacobian(grad, variables, vectorize=False)
    hess.name = "hessian"

    f_hess = compile_with_packed_inputs(
        [("x", variables), ("theta", parameters), *structure_inputs],
        hess,
        mode=mode,
        on_unused_input="ignore",
    )

    return hess, f_hess


def compile_pytensor_hessp_function(
    grad: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    structure_inputs: Sequence[pt.TensorVariable],
    mode: str | None = None,
) -> tuple[pt.TensorVariable, Function]:
    p = pt.tensor("p", shape=grad.type.shape, dtype=grad.type.dtype)
    hessp = make_jvp(grad, variables, p)
    hessp.name = "hessp"

    f_hessp = compile_with_packed_inputs(
        [("x", variables), p, ("theta", parameters), *structure_inputs],
        hessp,
        mode=mode,
        on_unused_input="ignore",
    )

    return hessp, f_hessp


def compile_pytensor_cge_functions(
    cge_model: CGEModel,
    functions_to_compile: Sequence[CompiledFunctions],
    step_method: StepMethod,
    vectorize_jacobian: bool,
    sparse_solver: SparseSolver,
    mode: str | None = None,
    use_scan_path: bool = False,
    use_sparse_matrices: bool = True,
) -> tuple[Any, ...]:
    """
    Compile the model's functions with its data and pins as inputs, and bind the model's own values to them.

    The compiled graphs do not hold the data, so models that differ only in their data share them through the compile
    cache. The first returned value is the model's :class:`~cge_modeling.compile.structure.ModelStructure`. Each
    returned function takes the arguments it is documented with on :class:`~cge_modeling.CGEModel`.
    Besides the solver functions, it returns ``f_unpinned_system(x, theta)``, and with ``"root"`` compiled
    ``f_unpinned_system_and_jac(x, theta)``, which evaluate the equations the pins replace.
    """
    if step_method not in STEP_FUNCTIONS:
        raise ValueError(
            f"Unknown step_method {step_method!r}. Use one of {sorted(STEP_FUNCTIONS)}."
        )
    linear_solver = sparse_linear_solver(sparse_solver)
    if sparse_solver != SuperLU() and not use_sparse_matrices:
        raise ValueError(
            f"sparse_solver={sparse_solver!r} only applies to sparse Jacobians; set use_sparse_matrices=True."
        )
    if use_sparse_matrices and use_scan_path and "path" in functions_to_compile:
        raise ValueError(
            "use_sparse_matrices=True requires the Python-loop path; set use_scan_path=False."
        )

    system, variables, parameters, data = system_with_data_input(cge_model)
    structure = model_structure(
        system, variables, parameters, data=data, data_values=data_values(cge_model), mode=mode
    )
    n_equations = system.type.shape[0]
    pinned = pt.vector("pinned", dtype="bool", shape=(n_equations,))
    positions = pt.vector("positions", dtype="int64", shape=(n_equations,))
    system = pin_equations(system, variables, pinned=pinned, positions=positions)

    structure_inputs = [data, pinned, positions]
    pinned_values = [structure.data, structure.pinned, structure.positions]
    unpinned_values = [structure.data, np.zeros_like(structure.pinned), structure.positions]

    raw_system = compile_with_packed_inputs(
        [("x", variables), ("theta", parameters), *structure_inputs],
        system,
        mode=mode,
        on_unused_input="ignore",
    )
    f_system = BoundFunction(raw_system, values=pinned_values)
    f_unpinned_system = BoundFunction(raw_system, values=unpinned_values)

    f_jac = None
    f_resid = None
    f_grad = None
    f_hess = None
    f_hessp = None
    f_path: Callable[..., Any] | None = None
    f_sparse_system_and_jac = None
    f_unpinned_system_and_jac = None

    # The Jacobian is reused by the path if both root and path are requested
    jac = None

    if use_sparse_matrices and {"root", "path"} & set(functions_to_compile):
        compressed, seeds = compressed_jacobian(system, variables, mode=structure.layout.mode)

    def sparse_bound_inputs(
        values: Sequence[np.ndarray], layout: SparseJacobianLayout
    ) -> list[tuple[pt.TensorVariable, np.ndarray]]:
        return [*zip(structure_inputs, values, strict=True), (seeds, layout.seeds())]

    if "root" in functions_to_compile and use_sparse_matrices:
        f_sparse_system_and_jac = compile_sparse_system_and_jacobian(
            system,
            variables,
            parameters,
            compressed=compressed,
            layout=structure.layout,
            bound_inputs=sparse_bound_inputs(pinned_values, structure.layout),
            mode=mode,
        )
        f_unpinned_system_and_jac = compile_sparse_system_and_jacobian(
            system,
            variables,
            parameters,
            compressed=compressed,
            layout=structure.unpinned_layout,
            bound_inputs=sparse_bound_inputs(unpinned_values, structure.unpinned_layout),
            mode=mode,
        )
    elif "root" in functions_to_compile:
        jac, raw_jac = compile_pytensor_jacobian_function(
            system,
            variables,
            parameters,
            vectorize_jacobian=vectorize_jacobian,
            structure_inputs=structure_inputs,
            mode=mode,
        )
        f_jac = BoundFunction(raw_jac, values=pinned_values)
        f_unpinned_jac = BoundFunction(raw_jac, values=unpinned_values)

        def f_unpinned_system_and_jac(x: np.ndarray, theta: np.ndarray) -> tuple[Any, Any]:
            return f_unpinned_system(x, theta), f_unpinned_jac(x, theta)

    if "minimize" in functions_to_compile:
        squared_loss, raw_resid = compile_pytensor_error_function(
            system, variables, parameters, structure_inputs=structure_inputs, mode=mode
        )
        grad, raw_grad = compile_pytensor_gradient_function(
            squared_loss,
            variables,
            parameters,
            cge_model.n_variables,
            structure_inputs=structure_inputs,
            mode=mode,
        )
        _hess, raw_hess = compile_pytensor_hess_function(
            grad, variables, parameters, structure_inputs=structure_inputs, mode=mode
        )
        _hessp, raw_hessp = compile_pytensor_hessp_function(
            grad, variables, parameters, structure_inputs=structure_inputs, mode=mode
        )
        f_resid, f_grad, f_hess, f_hessp = (
            BoundFunction(function, values=pinned_values)
            for function in (raw_resid, raw_grad, raw_hess, raw_hessp)
        )

    if "path" in functions_to_compile and use_scan_path:
        path_inputs, trajectory = symbolic_path(
            system,
            variables,
            parameters,
            step_method=step_method,
            vectorize_jacobian=vectorize_jacobian,
            structure_inputs=structure_inputs,
            jacobian=jac,
        )
        f_path = BoundFunction(
            compile_pytensor_function(path_inputs, trajectory, mode=mode, on_unused_input="ignore"),
            values=pinned_values,
        )
    elif "path" in functions_to_compile:
        if use_sparse_matrices:
            f_tangent = compile_sparse_path_tangent(
                system,
                variables,
                parameters,
                compressed=compressed,
                layout=structure.layout,
                bound_inputs=sparse_bound_inputs(pinned_values, structure.layout),
                linear_solver=linear_solver,
                mode=mode,
            )
        else:
            *tangent_inputs, x_step = path_tangent(
                system, variables, parameters, vectorize_jacobian=vectorize_jacobian, jacobian=jac
            )
            f_tangent = BoundFunction(
                compile_pytensor_function(
                    [*tangent_inputs, *structure_inputs],
                    x_step,
                    mode=mode,
                    on_unused_input="ignore",
                ),
                values=pinned_values,
            )

        f_path = partial(
            follow_path_with_python_loop,
            f_tangent=f_tangent,
            step_method=step_method,
            shapes=[obj.type.shape for obj in variables + parameters],
        )

    return (
        structure,
        f_system,
        f_jac,
        f_resid,
        f_grad,
        f_hess,
        f_hessp,
        f_path,
        f_sparse_system_and_jac,
        f_unpinned_system,
        f_unpinned_system_and_jac,
    )
