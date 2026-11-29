from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import numpy as np
import pytensor.tensor as pt
import scipy.sparse as sp

from numba import njit
from pytensor.compile.mode import Mode
from pytensor.graph.replace import vectorize_graph
from scipy.sparse.linalg import spsolve

from cge_modeling.compile.pytensor_tools import compile_with_packed_inputs, pushforward
from cge_modeling.sparsity import jacobian_sparsity_vjp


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

    Attributes
    ----------
    shape : tuple of int
        Shape of the full Jacobian.
    indices : ndarray of int
        CSC row indices of the structural nonzeros.
    indptr : ndarray of int
        CSC column pointers.
    gather_colors : ndarray of int
        For each structural nonzero in CSC order, the color whose pushforward holds its value.
    """

    shape: tuple[int, int]
    indices: np.ndarray
    indptr: np.ndarray
    gather_colors: np.ndarray

    @classmethod
    def from_pattern(cls, pattern: np.ndarray, colors: np.ndarray) -> "SparseJacobianLayout":
        csc_pattern = sp.csc_matrix(pattern)
        csc_pattern.sort_indices()
        columns = np.repeat(np.arange(pattern.shape[1]), np.diff(csc_pattern.indptr))
        return cls(
            shape=pattern.shape,
            indices=csc_pattern.indices,
            indptr=csc_pattern.indptr,
            gather_colors=colors[columns],
        )

    def assemble(self, compressed: np.ndarray) -> sp.csc_matrix:
        """Build the CSC Jacobian from ``compressed``, the pushforwards of shape ``(n_colors, n_rows)``."""
        values = compressed[self.gather_colors, self.indices]
        return sp.csc_matrix((values, self.indices, self.indptr), shape=self.shape)


def compressed_jacobian(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
) -> tuple[pt.TensorVariable, SparseJacobianLayout]:
    """
    Build the compressed Jacobian of ``system`` with respect to ``variables``, one pushforward per column color.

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
        Graph of shape ``(n_colors, n_rows)`` whose row ``c`` is the Jacobian times the indicator of color ``c``.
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
    colors = color_jacobian_columns(pattern)

    tangent = pt.vector("tangent", shape=(n_variables,))
    [jvp] = pushforward([system], variables, pt.unpack(tangent, packed_shapes=shapes))
    seeds = pt.constant(
        (colors[None, :] == np.arange(colors.max(initial=-1) + 1)[:, None]).astype(system.dtype)
    )
    compressed = cast(pt.TensorVariable, vectorize_graph(jvp, replace={tangent: seeds}))

    return compressed, SparseJacobianLayout.from_pattern(pattern, colors)


def compile_sparse_system_and_jacobian(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    compressed: pt.TensorVariable,
    layout: SparseJacobianLayout,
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
    mode : str or Mode, optional
        PyTensor compile mode.

    Returns
    -------
    f : callable
        The fused residual and sparse Jacobian function.
    """
    f_compressed = compile_with_packed_inputs(
        inputs=[("x", variables), ("theta", parameters)], outputs=[system, compressed], mode=mode
    )

    def system_and_sparse_jacobian(
        x: np.ndarray, theta: np.ndarray
    ) -> tuple[np.ndarray, sp.csc_matrix]:
        residual, compressed_values = f_compressed(x, theta)
        return np.asarray(residual), layout.assemble(np.asarray(compressed_values))

    return system_and_sparse_jacobian


def compile_sparse_path_tangent(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    compressed: pt.TensorVariable,
    layout: SparseJacobianLayout,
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
        outputs=[system_pushforward, compressed],
        mode=mode,
    )

    def sparse_path_tangent(x: np.ndarray, theta: np.ndarray, theta_step: np.ndarray) -> np.ndarray:
        b_times_step, compressed_values = f_linearization(x, theta, theta_step)
        return spsolve(layout.assemble(np.asarray(compressed_values)), -np.asarray(b_times_step))

    return sparse_path_tangent
