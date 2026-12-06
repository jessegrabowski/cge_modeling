from dataclasses import dataclass

import numpy as np
import pytensor.tensor as pt
import scipy.sparse as sp

from pytensor.compile.mode import Mode

from cge_modeling.compile.cache import cached_for_graph_and_data
from cge_modeling.compile.pytensor_tools import compile_with_packed_inputs
from cge_modeling.compile.sparse import (
    SparseJacobianLayout,
    color_jacobian_columns,
    color_jacobian_rows,
)
from cge_modeling.sparsity import jacobian_sparsity_vjp


@dataclass(frozen=True)
class ModelStructure:
    """
    The values a model binds to its compiled functions, which its equations and data fix.

    The arrays are read-only, because one structure serves every model with the same equations and data.

    Attributes
    ----------
    data : ndarray
        The model's data, packed as the ``data`` input of the system reads them.
    pinned : ndarray of bool
        One entry per equation, True where a pin replaces the equation because the data leave an unknown that no
        equation determines.
    positions : ndarray of int
        One entry per equation, the position in ``x`` of the unknown a replaced equation pins. Zero elsewhere.
    layout : SparseJacobianLayout
        Coloring and CSC layout of the Jacobian with the pins in place.
    unpinned_layout : SparseJacobianLayout
        Coloring and CSC layout of the Jacobian of the model's own equations, in the same direction as ``layout``.
    """

    data: np.ndarray
    pinned: np.ndarray
    positions: np.ndarray
    layout: SparseJacobianLayout
    unpinned_layout: SparseJacobianLayout

    @property
    def equations(self) -> np.ndarray:
        """Positions of the equations the pins replace."""
        return np.flatnonzero(self.pinned)

    @property
    def unknowns(self) -> np.ndarray:
        """Position in ``x`` of the unknown each replaced equation pins."""
        return self.positions[self.pinned]


def model_structure(
    system: pt.TensorVariable,
    variables: list[pt.TensorVariable],
    parameters: list[pt.TensorVariable],
    data: pt.TensorVariable,
    data_values: np.ndarray,
    mode: str | Mode | None = None,
) -> ModelStructure:
    """
    Return the structure of a system at its data, computed once for each system graph and each value of the data.

    The sparsity pattern of the Jacobian reads the data, so a mask built from data removes the entries it zeroes. The
    pattern treats variable and parameter values as unknown, so it holds at every point.

    Parameters
    ----------
    system : TensorVariable
        Flat vector of model residuals, without pins.
    variables : list of TensorVariable
        Variables of the system.
    parameters : list of TensorVariable
        Parameters of the system.
    data : TensorVariable
        Flat vector input the system reads its data from.
    data_values : ndarray
        Value of ``data``.
    mode : str or Mode, optional
        PyTensor compile mode for the pattern function.

    Returns
    -------
    structure : ModelStructure
        The pins, layouts and data the model binds to its compiled functions.
    """

    def compute() -> ModelStructure:
        f_pattern = compile_with_packed_inputs(
            [("x", variables), ("theta", parameters), data],
            jacobian_sparsity_vjp(system, variables, fixed_inputs=[data]),
            mode=mode,
            on_unused_input="ignore",
        )
        n_variables = sum(int(np.prod(variable.type.shape)) for variable in variables)
        n_parameters = sum(int(np.prod(parameter.type.shape)) for parameter in parameters)
        pattern = np.asarray(
            f_pattern(np.ones(n_variables), np.ones(n_parameters), data_values), dtype=bool
        )
        return _structure_from_pattern(pattern, data_values)

    # The pattern is a function of the system graph, so keying on the system skips building the pattern graph on a hit.
    return cached_for_graph_and_data(
        [*variables, *parameters, data], system, data_values, compute=compute
    )


def _structure_from_pattern(pattern: np.ndarray, data: np.ndarray) -> ModelStructure:
    # cge_modeling.tools.calibration imports the compile modules.
    from cge_modeling.tools.calibration import solve_order

    _, equations, unknowns = solve_order(pattern)
    pinned = np.zeros(pattern.shape[0], dtype=bool)
    pinned[equations] = True
    positions = np.zeros(pattern.shape[0], dtype=np.int64)
    positions[equations] = unknowns

    unpinned_pattern = sp.csr_array(pattern)
    indicators = sp.csr_array(
        (np.ones(equations.size, dtype=bool), (equations, unknowns)), shape=pattern.shape
    )
    pinned_pattern = sp.csr_array(unpinned_pattern.multiply((~pinned)[:, None]) + indicators)

    column_colors = color_jacobian_columns(pinned_pattern)
    # A pinned row's own equation stays in the graph behind the pin, and a pullback multiplies its partials by zero,
    # which an infinite partial turns into NaN. Coloring that row by its original entries keeps any such NaN off the
    # entries of rows that share its color.
    row_colors = color_jacobian_rows((pinned_pattern + unpinned_pattern).astype(bool))
    if column_colors.max(initial=-1) <= row_colors.max(initial=-1):
        layout = SparseJacobianLayout.from_pattern(pinned_pattern, column_colors, mode="forward")
        unpinned_colors = color_jacobian_columns(unpinned_pattern)
    else:
        layout = SparseJacobianLayout.from_pattern(pinned_pattern, row_colors, mode="reverse")
        unpinned_colors = color_jacobian_rows(unpinned_pattern)

    for array in (data, pinned, positions):
        array.flags.writeable = False
    return ModelStructure(
        data=data,
        pinned=pinned,
        positions=positions,
        layout=layout,
        unpinned_layout=SparseJacobianLayout.from_pattern(
            unpinned_pattern, unpinned_colors, mode=layout.mode
        ),
    )
