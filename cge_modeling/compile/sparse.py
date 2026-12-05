import warnings

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import pytensor.tensor as pt
import scipy.sparse as sp

from numba import njit
from pytensor.compile.mode import Mode
from pytensor.graph.replace import vectorize_graph

from cge_modeling.compile.constants import SparseSolver
from cge_modeling.compile.pytensor_tools import (
    compile_with_packed_inputs,
    pullback_vector,
    pushforward,
)
from cge_modeling.solvers.sparse_root.direction import LinearSolver, superlu_solve
from cge_modeling.sparsity import jacobian_sparsity_vjp


def sparse_linear_solver(sparse_solver: SparseSolver) -> LinearSolver:
    """
    Return a function that solves a sparse linear system with SuperLU or UMFPACK.

    SuperLU ships with SciPy. UMFPACK needs the optional ``scikit-umfpack`` package.

    Parameters
    ----------
    sparse_solver : {"superlu", "umfpack"}
        The direct solver to use.

    Returns
    -------
    solve : callable
        ``solve(A, b) -> x`` for a square CSC matrix ``A``. The UMFPACK solve raises ``UmfpackWarning`` on a singular
        matrix.
    """
    if sparse_solver == "superlu":
        return superlu_solve
    if sparse_solver == "umfpack":
        try:
            import scikits.umfpack as umfpack
        except ImportError:
            raise ImportError(
                "sparse_solver='umfpack' needs the scikit-umfpack package. Install it with "
                "`conda install -c conda-forge scikit-umfpack`, or use sparse_solver='superlu'."
            ) from None

        def umfpack_solve(matrix: sp.spmatrix, rhs: np.ndarray) -> np.ndarray:
            # UMFPACK returns finite zeros for a singular matrix and only warns, which callers would take as a step.
            with warnings.catch_warnings():
                warnings.simplefilter("error", category=umfpack.UmfpackWarning)
                return umfpack.spsolve(matrix, rhs)

        return umfpack_solve
    raise ValueError(f"Unknown sparse_solver {sparse_solver!r}. Use 'superlu' or 'umfpack'.")


def color_jacobian_columns(pattern: np.ndarray) -> np.ndarray:
    """
    Color the columns of a Jacobian sparsity pattern so that no two columns of one color share a nonzero row.

    Columns are colored greedily in order of decreasing distance-2 degree, each taking the smallest color that no
    column sharing a row with it already has. The algorithm is ``partial_distance2_coloring`` from
    SparseMatrixColorings.jl (Dalle and Montoison, https://github.com/gdalle/SparseMatrixColorings.jl, MIT license),
    ported from its Python adaptation in asdex 0.6.2 (Hill, https://github.com/adrhill/asdex, MIT license).

    Parameters
    ----------
    pattern : ndarray of bool
        Structural nonzeros of the Jacobian, of shape ``(n_rows, n_columns)``.

    Returns
    -------
    colors : ndarray of int
        Color of each column, numbered from 0.
    """
    rows, columns = np.nonzero(pattern)
    return _greedy_distance2_coloring(
        side=columns, other=rows, n_side=pattern.shape[1], n_other=pattern.shape[0]
    )


def color_jacobian_rows(pattern: np.ndarray) -> np.ndarray:
    """
    Color the rows of a Jacobian sparsity pattern so that no two rows of one color share a nonzero column.

    Rows are colored with the same greedy distance-2 algorithm as :func:`color_jacobian_columns`, with the roles of
    rows and columns swapped.

    Parameters
    ----------
    pattern : ndarray of bool
        Structural nonzeros of the Jacobian, of shape ``(n_rows, n_columns)``.

    Returns
    -------
    colors : ndarray of int
        Color of each row, numbered from 0.
    """
    rows, columns = np.nonzero(pattern)
    return _greedy_distance2_coloring(
        side=rows, other=columns, n_side=pattern.shape[0], n_other=pattern.shape[1]
    )


def _greedy_distance2_coloring(
    side: np.ndarray, other: np.ndarray, n_side: int, n_other: int
) -> np.ndarray:
    """Color the ``side`` vertices of the bipartite graph whose edges are ``(side[e], other[e])``."""
    side, other = side.astype(np.int32), other.astype(np.int32)
    side_indptr, side_neighbors = _incidence(side, other, n_side)
    other_indptr, other_neighbors = _incidence(other, side, n_other)
    degrees = _distance2_degrees(n_side, side_indptr, side_neighbors, other_indptr, other_neighbors)
    order = np.argsort(-degrees, kind="stable")
    return _distance2_coloring(
        n_side, side_indptr, side_neighbors, other_indptr, other_neighbors, order
    ).astype(np.int64)


def _incidence(
    vertices: np.ndarray, neighbors: np.ndarray, n_vertices: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the CSR adjacency of a bipartite graph side, with each vertex's neighbors sorted ascending.

    Ported from ``_build_csr`` in asdex 0.6.2 (https://github.com/adrhill/asdex, MIT license)."""
    order = np.lexsort((neighbors, vertices))
    counts = np.bincount(vertices[order], minlength=n_vertices).astype(np.int32)
    indptr = np.zeros(n_vertices + 1, dtype=np.int32)
    np.cumsum(counts, out=indptr[1:])
    return indptr, neighbors[order].astype(np.int32)


@njit(cache=True)
def _distance2_degrees(n_vertices, side_indptr, side_neighbors, other_indptr, other_neighbors):
    """Count the distance-2 neighbors of each vertex.

    Ported from asdex 0.6.2 (https://github.com/adrhill/asdex, MIT license), which adapts the LargestFirst order of
    SparseMatrixColorings.jl (https://github.com/gdalle/SparseMatrixColorings.jl, MIT license)."""
    # A vertex's stamp marks the distance-2 neighbors already counted for it, so no per-vertex set is allocated.
    visited = np.zeros(n_vertices, dtype=np.int32)
    degrees = np.zeros(n_vertices, dtype=np.int32)
    for vertex in range(n_vertices):
        stamp = vertex + 1
        for position in range(side_indptr[vertex], side_indptr[vertex + 1]):
            middle = side_neighbors[position]
            for other_position in range(other_indptr[middle], other_indptr[middle + 1]):
                neighbor = other_neighbors[other_position]
                if neighbor != vertex and visited[neighbor] != stamp:
                    degrees[vertex] += 1
                    visited[neighbor] = stamp
    return degrees


@njit(cache=True)
def _distance2_coloring(
    n_vertices, side_indptr, side_neighbors, other_indptr, other_neighbors, order
):
    """Give each vertex, in ``order``, the smallest color none of its distance-2 neighbors has.

    Ported from asdex 0.6.2 (https://github.com/adrhill/asdex, MIT license), which adapts
    ``partial_distance2_coloring`` from SparseMatrixColorings.jl (https://github.com/gdalle/SparseMatrixColorings.jl,
    MIT license)."""
    # forbidden[color] == stamp marks a color a distance-2 neighbor of the current vertex already uses.
    colors = np.full(n_vertices, -1, dtype=np.int32)
    forbidden = np.zeros(n_vertices + 1, dtype=np.int32)
    for vertex in order:
        stamp = vertex + 1
        for position in range(side_indptr[vertex], side_indptr[vertex + 1]):
            middle = side_neighbors[position]
            for other_position in range(other_indptr[middle], other_indptr[middle + 1]):
                neighbor_color = colors[other_neighbors[other_position]]
                if neighbor_color >= 0:
                    forbidden[neighbor_color] = stamp
        color = 0
        while color < n_vertices and forbidden[color] == stamp:
            color += 1
        colors[vertex] = color
    return colors


@dataclass(frozen=True)
class SparseJacobianLayout:
    """
    Where each entry of a compressed Jacobian goes in the CSC form of the full Jacobian.

    A forward-mode compressed Jacobian holds one pushforward per column color, of shape ``(n_colors, n_rows)``. A
    reverse-mode one holds one pullback per row color, of shape ``(n_colors, n_columns)``.

    Attributes
    ----------
    shape : tuple of int
        Shape of the full Jacobian.
    mode : {"forward", "reverse"}
        Direction the Jacobian is compressed in.
    indices : ndarray of int
        CSC row indices of the structural nonzeros.
    indptr : ndarray of int
        CSC column pointers.
    gather_colors : ndarray of int
        For each structural nonzero in CSC order, the row of the compressed Jacobian that holds its value.
    gather_positions : ndarray of int
        For each structural nonzero in CSC order, the column of the compressed Jacobian that holds its value: its row
        in forward mode, its column in reverse mode.
    """

    shape: tuple[int, int]
    mode: Literal["forward", "reverse"]
    indices: np.ndarray
    indptr: np.ndarray
    gather_colors: np.ndarray
    gather_positions: np.ndarray

    @classmethod
    def from_pattern(
        cls, pattern: np.ndarray, colors: np.ndarray, *, mode: Literal["forward", "reverse"]
    ) -> "SparseJacobianLayout":
        """Build the layout from the sparsity pattern and the column colors (forward) or row colors (reverse)."""
        csc_pattern = sp.csc_matrix(pattern)
        csc_pattern.sort_indices()
        rows = csc_pattern.indices
        columns = np.repeat(np.arange(pattern.shape[1]), np.diff(csc_pattern.indptr))
        if mode == "forward":
            gather_colors, gather_positions = colors[columns], rows
        else:
            gather_colors, gather_positions = colors[rows], columns
        return cls(
            shape=pattern.shape,
            mode=mode,
            indices=rows,
            indptr=csc_pattern.indptr,
            gather_colors=gather_colors,
            gather_positions=gather_positions,
        )

    def assemble(self, compressed: np.ndarray) -> sp.csc_matrix:
        """Build the CSC Jacobian from ``compressed``, the forward- or reverse-mode compressed Jacobian."""
        values = compressed[self.gather_colors, self.gather_positions]
        return sp.csc_matrix((values, self.indices, self.indptr), shape=self.shape)


def compressed_jacobian(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
) -> tuple[pt.TensorVariable, SparseJacobianLayout]:
    """
    Build the compressed Jacobian of ``system`` with respect to ``variables`` with the fewer of column or row colors.

    With no more column colors than row colors, the Jacobian is compressed in forward mode, one pushforward per column
    color. Otherwise it is compressed in reverse mode, one pullback per row color.

    Parameters
    ----------
    system : TensorVariable
        Flat vector of model residuals.
    variables : list of TensorVariable
        Variables to differentiate with respect to.
    parameters : list of TensorVariable
        Parameters of the system, needed to evaluate its sparsity pattern.

    Returns
    -------
    compressed : TensorVariable
        In forward mode, a graph of shape ``(n_colors, n_rows)`` whose row ``c`` is the Jacobian times the indicator of
        column color ``c``. In reverse mode, a graph of shape ``(n_colors, n_columns)`` whose row ``c`` is the indicator
        of row color ``c`` times the Jacobian.
    layout : SparseJacobianLayout
        Map from ``compressed`` to the CSC Jacobian.
    """
    shapes = [variable.type.shape for variable in variables]
    n_variables = sum(int(np.prod(shape)) for shape in shapes)

    pattern_function = compile_with_packed_inputs(
        inputs=[("x", variables), ("theta", parameters)],
        outputs=jacobian_sparsity_vjp(system, variables),
        on_unused_input="ignore",
    )
    n_parameters = sum(int(np.prod(parameter.type.shape)) for parameter in parameters)
    pattern = np.asarray(pattern_function(np.ones(n_variables), np.ones(n_parameters)), dtype=bool)
    column_colors = color_jacobian_columns(pattern)
    row_colors = color_jacobian_rows(pattern)

    if column_colors.max(initial=-1) <= row_colors.max(initial=-1):
        tangent = pt.vector("tangent", shape=(n_variables,))
        [jvp] = pushforward([system], variables, pt.unpack(tangent, packed_shapes=shapes))
        compressed = vectorize_graph(
            jvp, replace={tangent: _color_seeds(column_colors, dtype=system.dtype)}
        )
        layout = SparseJacobianLayout.from_pattern(pattern, column_colors, mode="forward")
    else:
        cotangent = pt.vector("cotangent", shape=(pattern.shape[0],))
        vjp = pullback_vector(f=system, wrt=variables, cotangent=cotangent)
        compressed = vectorize_graph(
            vjp, replace={cotangent: _color_seeds(row_colors, dtype=system.dtype)}
        )
        layout = SparseJacobianLayout.from_pattern(pattern, row_colors, mode="reverse")

    return cast(pt.TensorVariable, compressed), layout


def _color_seeds(colors: np.ndarray, dtype: str) -> pt.TensorConstant:
    """Return the indicator vector of each color as the rows of a constant matrix."""
    return pt.constant(
        (colors[None, :] == np.arange(colors.max(initial=-1) + 1)[:, None]).astype(dtype)
    )


def compile_sparse_system_and_jacobian(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    compressed: pt.TensorVariable,
    layout: SparseJacobianLayout,
    pins: tuple[pt.TensorVariable, pt.TensorVariable] | None,
    mode: str | Mode | None = None,
) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, sp.csc_matrix]]:
    """
    Compile ``f(x, theta) -> (residual, jacobian)``, with the Jacobian with respect to ``x`` as a CSC matrix.

    Parameters
    ----------
    system : TensorVariable
        Flat vector of model residuals.
    variables : list of TensorVariable
        Variables, packed into ``x``.
    parameters : list of TensorVariable
        Parameters, packed into ``theta``.
    compressed : TensorVariable
        Compressed Jacobian from :func:`compressed_jacobian`.
    layout : SparseJacobianLayout
        Layout of ``compressed`` from :func:`compressed_jacobian`.
    pins : tuple of TensorVariable, or None
        Boolean vector, one entry per equation, True where the equation is pinned, and integer vector of the
        position in ``x`` of the unknown each pinned equation fixes. Each pinned row of the Jacobian is replaced by
        the indicator of its unknown when the function runs. None leaves every row as ``compressed`` gives it.
    mode : str or Mode, optional
        PyTensor compile mode.

    Returns
    -------
    f : callable
        The fused residual and sparse Jacobian function.
    """
    f_compressed = compile_with_packed_inputs(
        inputs=[("x", variables), ("theta", parameters)],
        outputs=[system, compressed, *(pins or [])],
        mode=mode,
    )

    def system_and_sparse_jacobian(
        x: np.ndarray, theta: np.ndarray
    ) -> tuple[np.ndarray, sp.csc_matrix]:
        residual, compressed_values, *pin_values = f_compressed(x, theta)
        return np.asarray(residual), _assemble(layout, compressed_values, pin_values)

    return system_and_sparse_jacobian


def compile_sparse_path_tangent(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    compressed: pt.TensorVariable,
    layout: SparseJacobianLayout,
    linear_solver: LinearSolver,
    pins: tuple[pt.TensorVariable, pt.TensorVariable] | None,
    mode: str | Mode | None = None,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    r"""
    Compile the path tangent of :func:`~cge_modeling.compile.path.path_tangent` with a sparse Jacobian.

    The tangent solves :math:`A \, \Delta x = -B \, \Delta\theta`, where :math:`A` is the Jacobian with respect to the
    variables, assembled sparse, and :math:`B \, \Delta\theta` is one pushforward along the parameter step.

    Parameters
    ----------
    system : TensorVariable
        Flat vector of model residuals.
    variables : list of TensorVariable
        Variables, packed into ``x``.
    parameters : list of TensorVariable
        Parameters, packed into ``theta``.
    compressed : TensorVariable
        Compressed Jacobian from :func:`compressed_jacobian`.
    layout : SparseJacobianLayout
        Layout of ``compressed`` from :func:`compressed_jacobian`.
    linear_solver : callable
        Sparse direct solver called as ``linear_solver(A, b)``, such as one from :func:`sparse_linear_solver`.
    pins : tuple of TensorVariable, or None
        Boolean vector, one entry per equation, True where the equation is pinned, and integer vector of the
        position in ``x`` of the unknown each pinned equation fixes. Each pinned row of the Jacobian is replaced by
        the indicator of its unknown when the function runs. None leaves every row as ``compressed`` gives it.
    mode : str or Mode, optional
        PyTensor compile mode.

    Returns
    -------
    f_tangent : callable
        ``f_tangent(x, theta, theta_step) -> x_step``.
    """
    parameter_shapes = [parameter.type.shape for parameter in parameters]
    n_parameters = sum(int(np.prod(shape)) for shape in parameter_shapes)
    theta_step = pt.vector("theta_step", shape=(n_parameters,))
    [system_pushforward] = pushforward(
        [system], parameters, pt.unpack(theta_step, packed_shapes=parameter_shapes)
    )

    f_linearization = compile_with_packed_inputs(
        inputs=[("x", variables), ("theta", parameters), theta_step],
        outputs=[system_pushforward, compressed, *(pins or [])],
        mode=mode,
    )

    def sparse_path_tangent(x: np.ndarray, theta: np.ndarray, theta_step: np.ndarray) -> np.ndarray:
        b_times_step, compressed_values, *pin_values = f_linearization(x, theta, theta_step)
        return linear_solver(
            _assemble(layout, compressed_values, pin_values), -np.asarray(b_times_step)
        )

    return sparse_path_tangent


def _assemble(
    layout: SparseJacobianLayout, compressed_values: np.ndarray, pin_values: list[np.ndarray]
) -> sp.csc_matrix:
    jacobian = layout.assemble(np.asarray(compressed_values))
    if not pin_values:
        return jacobian
    pinned, unknowns = pin_values
    return _pin_rows(jacobian, pinned=np.asarray(pinned), unknowns=np.asarray(unknowns))


def _pin_rows(
    jacobian: sp.csc_matrix, *, pinned: np.ndarray, unknowns: np.ndarray
) -> sp.csc_matrix:
    """Return ``jacobian`` with each row where ``pinned`` is True replaced by the indicator of its entry in ``unknowns``."""
    rows = np.flatnonzero(pinned)
    if not rows.size:
        return jacobian
    indicators = sp.csc_matrix((np.ones(rows.size), (rows, unknowns[rows])), shape=jacobian.shape)
    return sp.csc_matrix(sp.diags((~pinned).astype(jacobian.dtype)) @ jacobian + indicators)
