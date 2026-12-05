import numpy as np
import pytensor.xtensor.math as pxm
import pytest
import scipy.sparse as sp

from cge_modeling import CGEModel
from cge_modeling import model as cm
from cge_modeling.tools.calibration import (
    UndeterminedBlockError,
    calibrate_entries,
    check_redundant_equations,
    compile_calibration_system,
    solve_order,
)


def test_solve_order_puts_joint_blocks_after_their_dependencies():
    incidence = np.array(
        [
            [True, False, False, False],
            [True, True, True, False],
            [False, True, True, False],
            [False, True, False, True],
        ]
    )

    blocks, unmatched_equations, unmatched_unknowns = solve_order(incidence)

    assert [sorted(block.unknowns.tolist()) for block in blocks] == [[0], [1, 2], [3]]
    assert [sorted(block.equations.tolist()) for block in blocks] == [[0], [1, 2], [3]]
    assert unmatched_equations.size == unmatched_unknowns.size == 0


def test_solve_order_reports_equations_and_unknowns_left_unmatched():
    incidence = np.array([[True, False], [True, False], [False, False]])

    _, unmatched_equations, unmatched_unknowns = solve_order(incidence)

    assert unmatched_equations.size == 2
    assert unmatched_unknowns.tolist() == [1]


def test_calibrate_solves_a_block_whose_equations_must_be_solved_jointly():
    with CGEModel() as model:
        x, y = cm.Variable("x"), cm.Variable("y")
        a, b = cm.Parameter("a"), cm.Parameter("b")
        cm.Equation("Sum", x + 2 * y, a)
        cm.Equation("Product", x * y, b)
    system = compile_calibration_system(model)

    entries, residual = calibrate_entries(
        system, data={"a": 7.0, "b": 6.0}, initial_values={}, max_iter=100
    )
    x_value, y_value = entries[:2]

    blocks, _, _ = solve_order(system.pattern[:, :2])
    assert [block.unknowns.size for block in blocks] == [2]
    np.testing.assert_allclose(residual, 0.0, atol=1e-12)
    np.testing.assert_allclose([x_value + 2 * y_value, x_value * y_value], [7.0, 6.0])


def test_calibrate_names_the_entries_no_equation_determines():
    with CGEModel() as model:
        x, y = cm.Variable("x"), cm.Variable("y")
        a = cm.Parameter("a")
        cm.Equation("Scale", y, a * x)
    system = compile_calibration_system(model)

    with pytest.raises(ValueError, match=r"No equation determines \['(x|y)'\]"):
        calibrate_entries(system, data={"a": 2.0}, initial_values={}, max_iter=100)


def test_calibrate_names_the_block_it_cannot_solve():
    with CGEModel() as model:
        x = cm.Variable("x")
        a = cm.Parameter("a")
        cm.Equation("Square", x**2, a)
    system = compile_calibration_system(model)

    with pytest.raises(ValueError, match=r"Could not solve \['Square'\] for \['x'\]"):
        calibrate_entries(system, data={"a": -1.0}, initial_values={}, max_iter=100)


def test_calibrate_rejects_a_block_whose_equations_do_not_depend_on_its_unknown():
    with CGEModel() as model:
        x = cm.Variable("x")
        switch, level, other = cm.Parameter("switch"), cm.Parameter("level"), cm.Parameter("other")
        cm.Equation("Switched", level, pxm.where(switch > 0, x, 0.0))
        cm.Equation("Consistency", level, other)
    system = compile_calibration_system(model)

    with pytest.raises(
        UndeterminedBlockError,
        match=r"\['Switched'\] does not depend on \['x'\] at the solution, so it cannot determine it\.",
    ):
        calibrate_entries(
            system,
            data={"switch": -1.0, "level": 0.0, "other": 0.0},
            initial_values={},
            max_iter=100,
        )


def test_calibrate_solves_for_the_nan_entries_of_given_data():
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        y = cm.Variable("y", dims="i")
        x, scale = cm.Parameter("x", dims="i"), cm.Parameter("scale", dims="i")
        cm.Equation("Scale", y, scale * x)
    system = compile_calibration_system(model)

    entries, _ = calibrate_entries(
        system,
        data={"y": [2.0, 6.0], "x": [1.0, 2.0], "scale": [2.0, np.nan]},
        initial_values={},
        max_iter=100,
    )

    np.testing.assert_allclose(
        entries[[name.startswith("scale") for name in system.entry_names]], [2.0, 3.0]
    )


def test_calibrate_rejects_names_that_are_not_model_objects_and_overlapping_inputs():
    with CGEModel() as model:
        x = cm.Variable("x")
        a = cm.Parameter("a")
        cm.Equation("Scale", x, 2 * a)
    system = compile_calibration_system(model)

    with pytest.raises(ValueError, match=r"\['b'\] are not variables or parameters"):
        calibrate_entries(system, data={"a": 1.0, "b": 1.0}, initial_values={}, max_iter=100)
    with pytest.raises(ValueError, match=r"\['a'\] are in both data and initial_values"):
        calibrate_entries(system, data={"a": 1.0}, initial_values={"a": 1.0}, max_iter=100)


@pytest.mark.parametrize("initial_values, root", [({}, 2.0), ({"x": -1.0}, -2.0)])
def test_calibrate_starts_from_initial_values_and_otherwise_inside_the_unit_interval(
    initial_values, root
):
    with CGEModel() as model:
        x = cm.Variable("x")
        a = cm.Parameter("a")
        cm.Equation("Square", x**2, a)
    system = compile_calibration_system(model)

    entries, _ = calibrate_entries(
        system, data={"a": 4.0}, initial_values=initial_values, max_iter=100
    )

    np.testing.assert_allclose(entries[0], root)


def test_calibrate_points_at_the_over_determining_equations_when_a_block_fails():
    with CGEModel() as model:
        x = cm.Variable("x")
        a, b = cm.Parameter("a"), cm.Parameter("b")
        cm.Equation("Square", x**2, a)
        cm.Equation("Consistency", a, b)
    system = compile_calibration_system(model)

    with pytest.raises(ValueError, match=r"over-determine the model: \['Consistency'\]"):
        calibrate_entries(system, data={"a": -1.0, "b": 2.0}, initial_values={}, max_iter=100)


def test_calibration_jacobian_columns_match_the_dense_jacobian_when_terms_share_a_cotangent():
    with CGEModel() as model:
        x, y, z = cm.Variable("x"), cm.Variable("y"), cm.Variable("z")
        total = cm.Parameter("total")
        cm.Equation("sum", total, x + y)
        cm.Equation("difference", x - y, z)
        cm.Equation("product", z, x * y)
    system = compile_calibration_system(model)
    values = np.array([2.0, 3.0, 0.5, 4.0])

    _, columns = system.residual_and_jacobian_columns(values, np.arange(4))

    expected = np.array(
        [
            [-1.0, -1.0, 0.0, 1.0],
            [1.0, -1.0, -1.0, 0.0],
            [-3.0, -2.0, 1.0, 0.0],
        ]
    )
    np.testing.assert_allclose(columns, expected)


@pytest.mark.parametrize("as_matrix", [np.asarray, sp.csc_array], ids=["dense", "sparse"])
def test_an_equation_implied_by_the_others_passes_the_check(as_matrix):
    jacobian = as_matrix(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]]))

    check_redundant_equations(
        jacobian, np.zeros(3), np.array([2]), ["a", "b", "twice a"], atol=1e-10
    )


@pytest.mark.parametrize(
    "jacobian, residual, message",
    [
        (
            [[1.0, 0.0], [2.0, 0.0]],
            [0.0, 0.5],
            r"'twice a' does not hold at this point",
        ),
        (
            [[1.0, 0.0], [0.0, 1.0]],
            [0.0, 0.0],
            r"'twice a' is not implied by the other equations",
        ),
    ],
    ids=["nonzero_residual", "independent_row"],
)
@pytest.mark.parametrize("as_matrix", [np.asarray, sp.csc_array], ids=["dense", "sparse"])
def test_an_equation_that_constrains_the_solution_fails_the_check(
    jacobian, residual, message, as_matrix
):
    with pytest.raises(ValueError, match=message):
        check_redundant_equations(
            as_matrix(np.array(jacobian)),
            np.array(residual),
            np.array([1]),
            ["a", "twice a"],
            atol=1e-10,
        )
