from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from graphlib import TopologicalSorter
from typing import TYPE_CHECKING, cast

import numpy as np
import pytensor.tensor as pt
import scipy.sparse as sp

from pytensor.graph.replace import vectorize_graph
from scipy.optimize import root
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching
from scipy.sparse.linalg import lsqr

from cge_modeling.base.utilities import subject_with_verb
from cge_modeling.compile.pytensor import xtensor_cge_primitives_to_pytensor
from cge_modeling.compile.pytensor_tools import compile_with_packed_inputs, pushforward
from cge_modeling.sparsity import jacobian_sparsity_vjp

if TYPE_CHECKING:
    from cge_modeling.base.cge import CGEModel

RESIDUAL_TOLERANCE = 1e-6
IMPLIED_EQUATION_RTOL = float(np.sqrt(np.finfo(float).eps))
DEFAULT_START = 0.8


class UndeterminedBlockError(ValueError):
    """A solved block whose equations do not depend on one of its unknowns, so they cannot determine it."""


@dataclass(frozen=True)
class CalibrationSystem:
    """
    The flat system of a model built in a ``with`` block, as a function of every variable and parameter entry.

    Entries are ordered as ``variable_dict_to_flat_array`` orders them: every variable, then every parameter, each
    raveled in C order. ``pattern[i, j]`` is True when equation element ``i`` can depend on entry ``j`` given the
    model's data when the system was compiled, so a mask built from data removes the entries it zeroes.
    """

    residual_and_jacobian_columns: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    pattern: np.ndarray
    equation_names: list[str]
    entry_names: list[str]
    entry_shapes: dict[str, tuple[int, ...]]


@dataclass(frozen=True)
class SolveBlock:
    """Equation elements and the unknown entries they determine together, as positions in the flat system."""

    equations: np.ndarray
    unknowns: np.ndarray


def residual_is_converged(residual: np.ndarray) -> bool:
    """Return whether ``residual`` is finite with half its squared norm below ``RESIDUAL_TOLERANCE``."""
    return bool(np.isfinite(residual).all() and 0.5 * np.sum(residual**2) < RESIDUAL_TOLERANCE)


def compile_calibration_system(model: "CGEModel") -> CalibrationSystem:
    """
    Compile the residual, Jacobian columns and structural sparsity pattern of a model built in a ``with`` block.

    Jacobian columns are pushforwards along one-hot tangents, so an equation that overflows leaves the derivatives of
    the other equations finite.
    """
    system, variables, parameters = xtensor_cge_primitives_to_pytensor(model)
    entries = [*variables, *parameters]
    shapes = [tensor.type.shape for tensor in entries]
    n_entries = sum(int(np.prod(shape)) for shape in shapes)

    tangent = pt.vector("tangent", shape=(n_entries,))
    tangent_columns = pt.matrix("tangent_columns", shape=(None, n_entries))
    [jvp] = pushforward([system], entries, pt.unpack(tangent, packed_shapes=shapes))
    jvp_columns = cast(pt.TensorVariable, vectorize_graph(jvp, replace={tangent: tangent_columns}))
    residual_and_jvp_columns = compile_with_packed_inputs(
        inputs=[("z", entries), tangent_columns], outputs=[system, jvp_columns]
    )

    def residual_and_jacobian_columns(values, columns):
        directions = np.zeros((len(columns), n_entries))
        directions[np.arange(len(columns)), columns] = 1.0
        residual, jacobian_rows = residual_and_jvp_columns(values, directions)
        return residual, jacobian_rows.T

    data = [model.get(name) for name in model.data_names]
    pattern_function = compile_with_packed_inputs(
        inputs=[("z", entries)], outputs=jacobian_sparsity_vjp(system, entries, fixed_inputs=data)
    )

    return CalibrationSystem(
        residual_and_jacobian_columns=residual_and_jacobian_columns,
        pattern=np.asarray(pattern_function(np.ones(n_entries)), dtype=bool),
        equation_names=model.unpacked_equation_names,
        entry_names=[*model.unpacked_variable_names, *model.unpacked_parameter_names],
        entry_shapes={
            model_object.name: shape
            for model_object, shape in zip(
                [*model.variables, *model.parameters], shapes, strict=True
            )
        },
    )


def solve_order(incidence: np.ndarray) -> tuple[list[SolveBlock], np.ndarray, np.ndarray]:
    """
    Decompose an equation-by-unknown incidence matrix into blocks that can be solved one after another.

    Each equation is matched to a distinct unknown it contains. The strongly connected components of the matched
    dependency graph are the blocks, returned so that every block depends only on unknowns solved by earlier ones.

    Parameters
    ----------
    incidence : ndarray of bool
        ``incidence[i, j]`` is True when equation ``i`` depends on unknown ``j``.

    Returns
    -------
    blocks : list of SolveBlock
        The blocks in solve order, with positions into the rows and columns of ``incidence``.
    unmatched_equations : ndarray of int
        Equations matched to no unknown. They hold only through the other equations or the data.
    unmatched_unknowns : ndarray of int
        Unknowns no equation can determine.
    """
    n_equations, n_unknowns = incidence.shape
    matched_unknown = maximum_bipartite_matching(sp.csr_array(incidence), perm_type="column")
    matched_equations = np.flatnonzero(matched_unknown >= 0)
    equation_of_unknown = np.full(n_unknowns, -1)
    equation_of_unknown[matched_unknown[matched_equations]] = matched_equations

    dependencies = [
        (equation, equation_of_unknown[unknown])
        for equation in matched_equations
        for unknown in np.flatnonzero(incidence[equation])
        if equation_of_unknown[unknown] not in (-1, equation)
    ]
    sources = [equation for equation, _ in dependencies]
    targets = [dependency for _, dependency in dependencies]
    graph = sp.csr_array(
        (np.ones(len(dependencies)), (sources, targets)), shape=(n_equations, n_equations)
    )
    _, component = connected_components(graph, directed=True, connection="strong")

    depends_on: dict[int, set[int]] = {
        int(component[equation]): set() for equation in matched_equations
    }
    for source, target in dependencies:
        if component[source] != component[target]:
            depends_on[int(component[source])].add(int(component[target]))

    blocks = []
    for label in TopologicalSorter(depends_on).static_order():
        equations = matched_equations[component[matched_equations] == label]
        blocks.append(SolveBlock(equations=equations, unknowns=matched_unknown[equations]))

    unmatched_equations = np.flatnonzero(matched_unknown < 0)
    unmatched_unknowns = np.flatnonzero(equation_of_unknown < 0)
    return blocks, unmatched_equations, unmatched_unknowns


def check_redundant_equations(
    jacobian: np.ndarray | sp.sparray | sp.spmatrix,
    residual: np.ndarray,
    redundant_equations: np.ndarray,
    equation_names: Sequence[str],
    *,
    atol: float,
) -> None:
    """
    Raise unless the equations in ``redundant_equations`` hold and the other equations imply them at this point.

    The other equations imply an equation when its Jacobian row is a combination of their rows, to a relative
    tolerance of ``IMPLIED_EQUATION_RTOL``.

    Parameters
    ----------
    jacobian : ndarray or sparse matrix
        Jacobian of every equation with respect to every unknown, at the point to check.
    residual : ndarray
        Residual of every equation at that point.
    redundant_equations : ndarray of int
        Positions of the equations to check.
    equation_names : sequence of str
        Name of every equation, for the error message.
    atol : float
        Largest absolute residual that counts as holding.
    """
    redundant_equations = np.asarray(redundant_equations, dtype=int)
    if not redundant_equations.size:
        return

    names = [equation_names[equation] for equation in redundant_equations]
    if np.any(np.abs(residual[redundant_equations]) > atol):
        raise ValueError(
            f"{subject_with_verb(names, singular='does', plural='do')} not hold at this point. Start from a point "
            "where every equation holds, such as the result of calibrate."
        )

    sparse_jacobian = sp.csr_array(jacobian)
    kept = np.setdiff1d(np.arange(residual.size), redundant_equations)
    kept_rows_as_columns = sparse_jacobian[kept, :].T
    not_implied = [
        name
        for name, equation in zip(names, redundant_equations, strict=True)
        if not _in_column_span(
            kept_rows_as_columns, sparse_jacobian[[equation], :].toarray().ravel()
        )
    ]
    if not_implied:
        pronoun = "it" if len(not_implied) == 1 else "them"
        raise ValueError(
            f"{subject_with_verb(not_implied, singular='is', plural='are')} not implied by the other equations at "
            f"this point. Replacing {pronoun} would drop a constraint on the solution."
        )


def _in_column_span(matrix: sp.sparray, vector: np.ndarray) -> bool:
    if not np.any(vector):
        return True
    residual_norm = lsqr(matrix, vector, atol=1e-12, btol=1e-12)[3]
    return bool(residual_norm <= IMPLIED_EQUATION_RTOL * np.linalg.norm(vector))


def flatten_entries(
    system: CalibrationSystem, values: Mapping[str, float | np.ndarray], fill: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the flat entry vector with ``values`` filled in, and a mask of the entries ``values`` gives.

    A NaN in ``values`` gives no value, so its entry is filled like the entries ``values`` leaves out.
    """
    unknown_names = set(values) - set(system.entry_shapes)
    if unknown_names:
        raise ValueError(f"{sorted(unknown_names)} are not variables or parameters of the model.")

    flat, given = [], []
    for name, shape in system.entry_shapes.items():
        size = int(np.prod(shape))
        if name in values:
            value = np.broadcast_to(np.asarray(values[name], dtype=float), shape).ravel()
            is_given = ~np.isnan(value)
            flat.append(np.where(is_given, value, fill))
            given.append(is_given)
        else:
            flat.append(np.full(size, fill))
            given.append(np.zeros(size, dtype=bool))
    return np.concatenate(flat), np.concatenate(given)


def solve_block(
    system: CalibrationSystem,
    entries: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    max_iter: int,
) -> None:
    """Solve the equations ``rows`` for the entries ``columns`` in place, holding every other entry fixed."""

    def block_residual_and_jacobian(values):
        entries[columns] = values
        residual, jacobian_columns = system.residual_and_jacobian_columns(entries, columns)
        return residual[rows], jacobian_columns[rows]

    result = root(
        block_residual_and_jacobian,
        entries[columns],
        jac=True,
        method="lm",
        options={"xtol": 1e-14, "ftol": 1e-14, "maxiter": max_iter},
    )
    entries[columns] = result.x
    residual, jacobian = block_residual_and_jacobian(result.x)
    equation_names = [system.equation_names[row] for row in rows]
    unknown_names = [system.entry_names[column] for column in columns]

    undetermined = np.flatnonzero(np.all(jacobian == 0.0, axis=0))
    if undetermined.size:
        single_equation = len(equation_names) == 1
        verb, pronoun = ("does", "it") if single_equation else ("do", "they")
        object_pronoun = "it" if undetermined.size == 1 else "them"
        raise UndeterminedBlockError(
            f"{equation_names} {verb} not depend on {[unknown_names[column] for column in undetermined]} at the "
            f"solution, so {pronoun} cannot determine {object_pronoun}. If you are using a data-dependent mask, "
            "calling cm.freeze_data can sometimes fix this. Otherwise, this is likely an issue with your model "
            "definition."
        )
    if not residual_is_converged(residual):
        raise ValueError(
            f"Could not solve {equation_names} for {unknown_names}: the residual is {residual}. "
            "Starting values in initial_values may help."
        )


def calibrate_entries(
    system: CalibrationSystem,
    data: Mapping[str, float | np.ndarray],
    initial_values: Mapping[str, float | np.ndarray],
    max_iter: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve for every entry ``data`` does not give, block by block.

    Parameters
    ----------
    system : CalibrationSystem
        The compiled system.
    data : dict of str to float or ndarray
        Known values, keyed by variable or parameter name. Calibration solves for the NaN entries of an array.
    initial_values : dict of str to float or ndarray
        Starting values for unknown entries, keyed by name. Unknown entries without one start at 0.8, inside the unit interval where shares and their complements ``1 - share`` are both valid.
    max_iter : int
        Iteration limit of each block's solve.

    Returns
    -------
    entries : ndarray
        Every entry, given or solved, in flat order.
    residual : ndarray
        The residual of every equation element at ``entries``.

    Raises
    ------
    ValueError
        If ``data`` leaves an unknown that no equation determines, or a block cannot be solved.
    """
    overlap = set(data) & set(initial_values)
    if overlap:
        raise ValueError(f"{sorted(overlap)} are in both data and initial_values.")

    starts, _ = flatten_entries(system=system, values=initial_values, fill=DEFAULT_START)
    entries, given = flatten_entries(system=system, values=data, fill=np.nan)
    unknown_columns = np.flatnonzero(~given)
    entries[unknown_columns] = starts[unknown_columns]

    blocks, unmatched_equations, unmatched_unknowns = solve_order(
        system.pattern[:, unknown_columns]
    )
    if unmatched_unknowns.size:
        names = [system.entry_names[unknown_columns[unknown]] for unknown in unmatched_unknowns]
        raise ValueError(f"No equation determines {names} given the data.")

    for block in blocks:
        try:
            solve_block(
                system=system,
                entries=entries,
                rows=block.equations,
                columns=unknown_columns[block.unknowns],
                max_iter=max_iter,
            )
        except UndeterminedBlockError:
            raise
        except ValueError as error:
            if not unmatched_equations.size:
                raise
            names = [system.equation_names[equation] for equation in unmatched_equations]
            raise ValueError(
                f"{error} The data over-determine the model: {names} contain no unknown, so data that "
                "disagree with them can leave this block without a solution."
            ) from error

    residual, _ = system.residual_and_jacobian_columns(entries, np.array([], dtype=int))
    return entries, residual
