import warnings

from collections.abc import Callable, Sequence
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
        matrix. It keeps the symbolic factorization of the last sparsity pattern it saw and analyzes again only when a
        matrix's pattern differs, so the Jacobians of one compiled model, which share a pattern, are analyzed once.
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
        return _UmfpackSolver(umfpack)
    raise ValueError(f"Unknown sparse_solver {sparse_solver!r}. Use 'superlu' or 'umfpack'.")


class _UmfpackSolver:
    """UMFPACK solve that runs the symbolic factorization again only when a matrix's sparsity pattern changes."""

    def __init__(self, umfpack):
        self.umfpack = umfpack
        self.context = None
        self.indptr: np.ndarray | None = None
        self.indices: np.ndarray | None = None

    def __call__(self, matrix: sp.spmatrix, rhs: np.ndarray) -> np.ndarray:
        csc = sp.csc_matrix(matrix, dtype=np.float64)
        # The matrix may share its index arrays with a SparseJacobianLayout, so it is never sorted in place.
        if not csc.has_sorted_indices:
            csc = sp.csc_matrix(csc.sorted_indices())

        # UMFPACK returns finite zeros for a singular matrix and only warns, which callers would take as a step.
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=self.umfpack.UmfpackWarning)
            if not self._has_analyzed(csc):
                context = self.umfpack.UmfpackContext(
                    "dl" if csc.indices.dtype == np.int64 else "di"
                )
                context.symbolic(csc)
                self.context = context
                self.indptr, self.indices = csc.indptr.copy(), csc.indices.copy()
            self.context.numeric(csc)
            return self.context.solve(
                self.umfpack.UMFPACK_A, csc, np.asarray(rhs), autoTranspose=True
            )

    def _has_analyzed(self, csc: sp.csc_matrix) -> bool:
        return (
            self.context is not None
            and np.array_equal(csc.indptr, self.indptr)
            and np.array_equal(csc.indices, self.indices)
        )


def color_jacobian_columns(pattern: np.ndarray | sp.sparray) -> np.ndarray:
    """
    Color the columns of a Jacobian sparsity pattern so that no two columns of one color share a nonzero row.

    Columns are colored greedily in order of decreasing distance-2 degree, each taking the smallest color that no
    column sharing a row with it already has. The algorithm is ``partial_distance2_coloring`` from
    SparseMatrixColorings.jl (Dalle and Montoison, https://github.com/gdalle/SparseMatrixColorings.jl, MIT license),
    ported from its Python adaptation in asdex 0.6.2 (Hill, https://github.com/adrhill/asdex, MIT license).

    Parameters
    ----------
    pattern : ndarray or sparse array of bool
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


def color_jacobian_rows(pattern: np.ndarray | sp.sparray) -> np.ndarray:
    """
    Color the rows of a Jacobian sparsity pattern so that no two rows of one color share a nonzero column.

    Rows are colored with the same greedy distance-2 algorithm as :func:`color_jacobian_columns`, with the roles of
    rows and columns swapped.

    Parameters
    ----------
    pattern : ndarray or sparse array of bool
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
    colors : ndarray of int
        Color of each column in forward mode, of each row in reverse mode.
    """

    shape: tuple[int, int]
    mode: Literal["forward", "reverse"]
    indices: np.ndarray
    indptr: np.ndarray
    gather_colors: np.ndarray
    gather_positions: np.ndarray
    colors: np.ndarray

    @classmethod
    def from_pattern(
        cls,
        pattern: np.ndarray | sp.sparray,
        colors: np.ndarray,
        *,
        mode: Literal["forward", "reverse"],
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
            colors=colors,
        )

    def seeds(self) -> np.ndarray:
        """Return the indicator vector of each color as the rows of a matrix, the seeds of the compressed Jacobian."""
        return (self.colors[None, :] == np.arange(self.colors.max(initial=-1) + 1)[:, None]).astype(
            np.float64
        )

    def assemble(self, compressed: np.ndarray) -> sp.csc_matrix:
        """Build the CSC Jacobian from ``compressed``, the forward- or reverse-mode compressed Jacobian."""
        values = compressed[self.gather_colors, self.gather_positions]
        return sp.csc_matrix((values, self.indices, self.indptr), shape=self.shape)


def compressed_jacobian(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    *,
    mode: Literal["forward", "reverse"],
) -> tuple[pt.TensorVariable, pt.TensorVariable]:
    """
    Build the compressed Jacobian of ``system`` with respect to ``variables`` for any coloring in direction ``mode``.

    The seeds are an input, so one graph serves every sparsity pattern compressed in the same direction.

    Parameters
    ----------
    system : TensorVariable
        Flat vector of model residuals.
    variables : list of TensorVariable
        Variables to differentiate with respect to.
    mode : {"forward", "reverse"}
        Compress with one pushforward per column color, or one pullback per row color.

    Returns
    -------
    compressed : TensorVariable
        In forward mode, a graph of shape ``(n_colors, n_rows)`` whose row ``c`` is the Jacobian times row ``c`` of
        ``seeds``. In reverse mode, a graph of shape ``(n_colors, n_columns)`` whose row ``c`` is row ``c`` of
        ``seeds`` times the Jacobian.
    seeds : TensorVariable
        Matrix input with one row per color, such as :meth:`SparseJacobianLayout.seeds`.
    """
    shapes = [variable.type.shape for variable in variables]
    n_variables = sum(int(np.prod(shape)) for shape in shapes)

    if mode == "forward":
        tangent = pt.vector("tangent", shape=(n_variables,), dtype=system.dtype)
        [jvp] = pushforward([system], variables, pt.unpack(tangent, packed_shapes=shapes))
        seeds = pt.matrix("seeds", shape=(None, n_variables), dtype=system.dtype)
        compressed = vectorize_graph(jvp, replace={tangent: seeds})
    else:
        cotangent = pt.vector("cotangent", shape=system.type.shape, dtype=system.dtype)
        vjp = pullback_vector(f=system, wrt=variables, cotangent=cotangent)
        seeds = pt.matrix("seeds", shape=(None, system.type.shape[0]), dtype=system.dtype)
        compressed = vectorize_graph(vjp, replace={cotangent: seeds})

    return cast(pt.TensorVariable, compressed), seeds


def compile_sparse_system_and_jacobian(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    compressed: pt.TensorVariable,
    layout: SparseJacobianLayout,
    bound_inputs: Sequence[tuple[pt.TensorVariable, np.ndarray]],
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
        Where each entry of ``compressed`` goes in the CSC Jacobian.
    bound_inputs : sequence of (TensorVariable, ndarray)
        Every other input of the graph, such as the seeds of ``compressed``, with the value it always takes.
    mode : str or Mode, optional
        PyTensor compile mode.

    Returns
    -------
    f : callable
        The fused residual and sparse Jacobian function.
    """
    f_compressed = compile_with_packed_inputs(
        inputs=[
            ("x", variables),
            ("theta", parameters),
            *(variable for variable, _ in bound_inputs),
        ],
        outputs=[system, compressed],
        mode=mode,
        on_unused_input="ignore",
    )
    values = [value for _, value in bound_inputs]

    def system_and_sparse_jacobian(
        x: np.ndarray, theta: np.ndarray
    ) -> tuple[np.ndarray, sp.csc_matrix]:
        residual, compressed_values = f_compressed(x, theta, *values)
        return np.asarray(residual), layout.assemble(np.asarray(compressed_values))

    return system_and_sparse_jacobian


def compile_sparse_path_tangent(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    compressed: pt.TensorVariable,
    layout: SparseJacobianLayout,
    bound_inputs: Sequence[tuple[pt.TensorVariable, np.ndarray]],
    linear_solver: LinearSolver,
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
        Where each entry of ``compressed`` goes in the CSC Jacobian.
    bound_inputs : sequence of (TensorVariable, ndarray)
        Every other input of the graph, such as the seeds of ``compressed``, with the value it always takes.
    linear_solver : callable
        Sparse direct solver called as ``linear_solver(A, b)``, such as one from :func:`sparse_linear_solver`.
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
        inputs=[
            ("x", variables),
            ("theta", parameters),
            theta_step,
            *(variable for variable, _ in bound_inputs),
        ],
        outputs=[system_pushforward, compressed],
        mode=mode,
        on_unused_input="ignore",
    )
    values = [value for _, value in bound_inputs]

    def sparse_path_tangent(x: np.ndarray, theta: np.ndarray, theta_step: np.ndarray) -> np.ndarray:
        b_times_step, compressed_values = f_linearization(x, theta, theta_step, *values)
        return linear_solver(
            layout.assemble(np.asarray(compressed_values)), -np.asarray(b_times_step)
        )

    return sparse_path_tangent
