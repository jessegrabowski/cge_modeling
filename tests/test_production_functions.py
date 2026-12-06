import numpy as np
import pandas as pd
import pytensor
import pytest

from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph import rewrite_graph
from pytensor.graph.traversal import explicit_graph_inputs, graph_inputs, io_toposort
from pytensor.scalar import Switch
from pytensor.tensor.elemwise import Elemwise
from pytensor.xtensor import as_xtensor

from cge_modeling import CGEModel
from cge_modeling import model as cm
from cge_modeling.base.utilities import variable_dict_to_flat_array
from cge_modeling.compile.path import path_tangent
from cge_modeling.compile.pytensor import xtensor_cge_primitives_to_pytensor
from cge_modeling.production_functions import (
    CES,
    CET,
    CobbDouglas,
    DixitStiglitz,
    Leontief,
)
from cge_modeling.tools.sam_estimation import SymbolicSAM


def lowered(xtensor):
    return rewrite_graph(xtensor.values, include=("lower_xtensor",))


def tensor_of(model_object):
    return model_object.owner.inputs[0]


def evaluate(xtensor, objects, point):
    """Evaluate ``xtensor`` at ``point``, a mapping from object names to values."""
    graph = lowered(xtensor)
    inputs = set(explicit_graph_inputs([graph]))
    values = {tensor_of(objects[name]): value for name, value in point.items()}
    return graph.eval({tensor: value for tensor, value in values.items() if tensor in inputs})


def evaluate_residual(equation, objects, point):
    return evaluate(equation.residual, objects, point)


def cobb_douglas_block(factor_shares):
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        Y = cm.Variable("Y", dims="i")
        K = cm.Variable("K", dims="i")
        L = cm.Variable("L", dims="i")
        P = cm.Variable("P", dims="i")
        r = cm.Parameter("r")
        w = cm.Parameter("w")
        alpha = cm.Parameter("alpha", dims="i")
        A = cm.Parameter("A", dims="i")
        equations = CobbDouglas(
            "Production of <dim:i>",
            output=Y,
            output_price=P,
            factors=[K, L],
            factor_prices=[r, w],
            factor_shares=factor_shares(alpha),
            tfp=A,
        )
    return (
        model,
        equations,
        {"Y": Y, "K": K, "L": L, "P": P, "r": r, "w": w, "alpha": alpha, "A": A},
    )


def cobb_douglas_equilibrium_point():
    K, alpha, A, r, w = np.array([2.0, 3.0]), np.array([0.3, 0.6]), np.array([1.7, 1.7]), 1.2, 0.8
    L = K * (1 - alpha) * r / (alpha * w)
    Y = A * K**alpha * L ** (1 - alpha)
    P = r * K / (alpha * Y)
    return {"Y": Y, "K": K, "L": L, "P": P, "r": r, "w": w, "alpha": alpha, "A": A}


def test_cobb_douglas_registers_production_then_one_demand_per_factor():
    model, equations, objects = cobb_douglas_block(lambda alpha: [alpha])

    assert [equation.name for equation in equations] == [
        "Production of <dim:i>",
        "Production of <dim:i>: demand for K",
        "Production of <dim:i>: demand for L",
    ]
    assert model.unpacked_equation_names == [
        "Production of a",
        "Production of b",
        "Production of a: demand for K",
        "Production of b: demand for K",
        "Production of a: demand for L",
        "Production of b: demand for L",
    ]

    point = cobb_douglas_equilibrium_point()
    for equation in equations:
        np.testing.assert_allclose(
            evaluate_residual(equation, objects, point), 0.0, atol=1e-12, err_msg=equation.name
        )


def test_missing_last_share_is_one_minus_the_others():
    _, implied, implied_objects = cobb_douglas_block(lambda alpha: [alpha])
    _, explicit, explicit_objects = cobb_douglas_block(lambda alpha: [alpha, 1 - alpha])

    point = cobb_douglas_equilibrium_point()
    point["P"] = point["P"] * 1.1
    for implied_equation, explicit_equation in zip(implied, explicit, strict=True):
        np.testing.assert_allclose(
            evaluate_residual(implied_equation, implied_objects, point),
            evaluate_residual(explicit_equation, explicit_objects, point),
        )


@pytest.mark.parametrize(
    "factor_prices, factor_shares, message",
    [
        (lambda r, w: [r], lambda alpha: [alpha], "one price per factor"),
        (
            lambda r, w: [r, w],
            lambda alpha: [],
            "Expected 2 factor shares, or 1 with the last implied",
        ),
    ],
    ids=["missing_price", "missing_shares"],
)
def test_cobb_douglas_rejects_mismatched_inputs(factor_prices, factor_shares, message):
    with pytest.raises(ValueError, match=message):
        with CGEModel():
            Y, K, L, P = (cm.Variable(name) for name in ("Y", "K", "L", "P"))
            r, w, alpha = (cm.Parameter(name) for name in ("r", "w", "alpha"))
            CobbDouglas(
                "Production",
                output=Y,
                output_price=P,
                factors=[K, L],
                factor_prices=factor_prices(r, w),
                factor_shares=factor_shares(alpha),
                tfp=1.0,
            )


def test_model_built_with_cobb_douglas_solves_to_the_analytic_equilibrium():
    with CGEModel() as model:
        Y, K, L, P = (cm.Variable(name) for name in ("Y", "K", "L", "P"))
        r, w, alpha, A, K_s = (cm.Parameter(name) for name in ("r", "w", "alpha", "A", "K_s"))
        CobbDouglas(
            "Production",
            output=Y,
            output_price=P,
            factors=[K, L],
            factor_prices=[r, w],
            factor_shares=[alpha],
            tfp=A,
        )
        cm.Equation("Capital supply", K, K_s)
    model.compile(functions_to_compile=("root",))

    parameters = {"r": 1.2, "w": 0.8, "alpha": 0.3, "A": 1.5, "K_s": 2.0}
    K_star = parameters["K_s"]
    L_star = (
        (1 - parameters["alpha"])
        * parameters["r"]
        * K_star
        / (parameters["alpha"] * parameters["w"])
    )
    Y_star = parameters["A"] * K_star ** parameters["alpha"] * L_star ** (1 - parameters["alpha"])
    P_star = parameters["r"] * K_star / (parameters["alpha"] * Y_star)
    start = {"Y": 1.0, "K": 1.0, "L": 1.0, "P": 1.0, **parameters}
    _, theta = variable_dict_to_flat_array(start, model.variables, model.parameters)

    result = model._solve_with_root(start, theta, progressbar=False, verbose=False)

    assert result.success
    np.testing.assert_allclose(result.x, [Y_star, K_star, L_star, P_star], rtol=1e-8)


def ces_block():
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        Y = cm.Variable("Y", dims="i")
        K = cm.Variable("K", dims="i")
        L = cm.Variable("L", dims="i")
        P = cm.Variable("P", dims="i")
        r = cm.Parameter("r")
        w = cm.Parameter("w")
        alpha = cm.Parameter("alpha", dims="i")
        A = cm.Parameter("A", dims="i")
        epsilon = cm.Parameter("epsilon", dims="i")
        equations = CES(
            "Value added in <dim:i>",
            output=Y,
            output_price=P,
            factors=[K, L],
            factor_prices=[r, w],
            factor_shares=[alpha],
            tfp=A,
            epsilon=epsilon,
        )
    objects = {"Y": Y, "K": K, "L": L, "P": P, "r": r, "w": w, "alpha": alpha, "A": A}
    return model, equations, {**objects, "epsilon": epsilon}


def ces_unit_cost_point():
    alpha, A, epsilon = np.array([0.3, 0.6]), np.array([1.5, 2.0]), np.array([0.7, 1.8])
    r, w, Y = 1.2, 0.8, np.array([3.0, 5.0])
    shares = np.stack([alpha, 1 - alpha])
    prices = np.array([r, w])[:, None]
    P = (shares**epsilon * prices ** (1 - epsilon)).sum(axis=0) ** (1 / (1 - epsilon)) / A
    K, L = Y / A * (shares * P * A / prices) ** epsilon
    return {
        "Y": Y,
        "K": K,
        "L": L,
        "P": P,
        "r": r,
        "w": w,
        "alpha": alpha,
        "A": A,
        "epsilon": epsilon,
    }


def test_ces_block_holds_when_the_output_price_is_the_unit_cost():
    model, equations, objects = ces_block()
    point = ces_unit_cost_point()

    assert model.unpacked_equation_names[:2] == ["Value added in a", "Value added in b"]
    for equation in equations:
        np.testing.assert_allclose(
            evaluate_residual(equation, objects, point), 0.0, atol=1e-12, err_msg=equation.name
        )


def test_ces_zero_profit_fails_off_the_unit_cost():
    _, equations, objects = ces_block()
    point = ces_unit_cost_point()
    point["P"] = point["P"] * 1.1

    assert np.all(np.abs(evaluate_residual(equations[0], objects, point)) > 1e-3)


def test_cet_block_holds_at_the_unit_revenue_and_on_the_frontier():
    with CGEModel() as model:
        X, E, D, P_X = (cm.Variable(name) for name in ("X", "E", "D", "P_X"))
        P_E, P_D, beta, A, omega = (
            cm.Parameter(name) for name in ("P_E", "P_D", "beta", "A", "omega")
        )
        equations = CET(
            "Transformation",
            output=X,
            output_price=P_X,
            products=[E, D],
            product_prices=[P_E, P_D],
            product_shares=[beta],
            tfp=A,
            omega=omega,
        )
    objects = {
        "X": X,
        "E": E,
        "D": D,
        "P_X": P_X,
        "P_E": P_E,
        "P_D": P_D,
        "beta": beta,
        "A": A,
        "omega": omega,
    }
    beta_value, A_value, omega_value, X_value = 0.7, 2.2, 0.6, 1.0
    shares, prices = np.array([beta_value, 1 - beta_value]), np.array([1.3, 0.9])
    P_X_value = (shares**-omega_value * prices ** (1 + omega_value)).sum() ** (
        1 / (1 + omega_value)
    ) / A_value
    E_value, D_value = X_value / A_value * (prices / (shares * P_X_value * A_value)) ** omega_value
    point = {
        "X": X_value,
        "E": E_value,
        "D": D_value,
        "P_X": P_X_value,
        "P_E": prices[0],
        "P_D": prices[1],
        "beta": beta_value,
        "A": A_value,
        "omega": omega_value,
    }
    exponent = (omega_value + 1) / omega_value
    frontier = A_value * (shares @ np.array([E_value, D_value]) ** exponent) ** (1 / exponent)

    assert model.equation_names == [
        "Transformation",
        "Transformation: supply of E",
        "Transformation: supply of D",
    ]
    for equation in equations:
        np.testing.assert_allclose(
            evaluate_residual(equation, objects, point), 0.0, atol=1e-12, err_msg=equation.name
        )
    np.testing.assert_allclose(frontier, X_value)


def payments_sam():
    payments = pd.DataFrame(
        [[0.0], [5.0]],
        index=pd.Index(["Capital", "Labor"], name="factor"),
        columns=pd.Index(["Block"], name="activity"),
    )
    return SymbolicSAM("sam", data=payments)


def capital_payment_cell():
    return payments_sam().sel(factor="Capital", activity="Block")


def empty_capital_cell_mask():
    return [capital_payment_cell().ne(0.0), True]


def two_factor_block(block, factor_shares, factor_mask=None, output_mask=None):
    with CGEModel() as model:
        Y, P_Y, K, L = (cm.Variable(name) for name in ("Y", "P_Y", "K", "L"))
        alpha, r, w = (cm.Parameter(name) for name in ("alpha", "r", "w"))
        factor_mask = None if factor_mask is None else factor_mask()
        output_mask = None if output_mask is None else output_mask()
        factor_inputs = {
            "output": Y,
            "output_price": P_Y,
            "factors": [K, L],
            "factor_prices": [r, w],
            "factor_shares": factor_shares(alpha),
            "factor_mask": factor_mask,
            "output_mask": output_mask,
        }
        if block == "CobbDouglas":
            CobbDouglas("Block", **factor_inputs, tfp=1.0)
        elif block == "CES":
            CES("Block", **factor_inputs, tfp=1.0, epsilon=0.5)
        elif block == "Leontief":
            Leontief("Block", **factor_inputs)
        else:
            CET(
                "Block",
                output=Y,
                output_price=P_Y,
                products=[K, L],
                product_prices=[r, w],
                product_shares=factor_shares(alpha),
                product_mask=factor_mask,
                output_mask=output_mask,
                tfp=1.0,
                omega=2.0,
            )
        cm.Equation("Output target", Y, 1.0)
    return model


@pytest.mark.parametrize(
    "factor_mask", [lambda: [False, True], empty_capital_cell_mask], ids=["constant", "sam"]
)
@pytest.mark.parametrize("block", ["CobbDouglas", "CES", "CET", "Leontief"])
def test_an_absent_factor_gives_zero_quantity_with_finite_derivatives(block, factor_mask):
    model = two_factor_block(block, lambda alpha: [alpha, 1 - alpha], factor_mask=factor_mask)
    system, variables, parameters = xtensor_cge_primitives_to_pytensor(model)
    *inputs, x_step = path_tangent(system, variables, parameters, vectorize_jacobian=False)
    f_tangent = pytensor.function(inputs, x_step)
    model.compile(functions_to_compile=["root"], use_sparse_matrices=False)

    point = {"Y": 1.0, "P_Y": 1.0, "K": 0.0, "L": 1.0, "alpha": 0.0, "r": 1.0, "w": 1.0}
    x, theta = variable_dict_to_flat_array(point, model.variables, model.parameters)
    theta_step = np.where([parameter.name == "w" for parameter in model.parameters], 0.1, 0.0)

    np.testing.assert_allclose(model.f_system(x, theta), 0.0, atol=1e-12)
    assert np.isfinite(model.f_jac(x, theta)).all()
    x_step = f_tangent(x, theta, theta_step)
    assert np.isfinite(x_step).all()
    assert x_step[[variable.name for variable in model.variables].index("K")] == 0.0


@pytest.mark.parametrize(
    "factor_mask", [None, lambda: [True, True]], ids=["no_mask", "all_present"]
)
@pytest.mark.parametrize("block", ["CobbDouglas", "CES", "CET", "Leontief"])
def test_a_block_whose_factors_are_all_present_builds_no_switch(block, factor_mask):
    model = two_factor_block(
        block, lambda alpha: [alpha, 1 - alpha], factor_mask=factor_mask, output_mask=lambda: True
    )
    residuals = [lowered(equation.residual) for equation in model.equations]

    assert not any(
        isinstance(node.op, Elemwise) and isinstance(node.op.scalar_op, Switch)
        for node in io_toposort([], residuals)
    )


@pytest.mark.parametrize("block", ["CobbDouglas", "CES", "CET", "Leontief"])
def test_an_absent_output_drops_its_price_and_zeroes_its_factors(block):
    model = two_factor_block(
        block, lambda alpha: [alpha, 1 - alpha], output_mask=lambda: capital_payment_cell().ne(0.0)
    ).compile(functions_to_compile=["root"], use_sparse_matrices=False)
    point = {"Y": 1.0, "P_Y": 3.0, "K": 0.0, "L": 0.0, "alpha": 0.5, "r": 1.0, "w": 1.0}
    x, theta = variable_dict_to_flat_array(point, model.variables, model.parameters)
    jacobian = np.asarray(model.f_jac(x, theta))
    price = [variable.name for variable in model.variables].index("P_Y")

    np.testing.assert_allclose(model.f_system(x, theta), 0.0, atol=1e-12)
    assert np.isfinite(jacobian).all()
    assert not jacobian[:, price].any()


def test_an_output_mask_over_some_sectors_drops_only_their_prices():
    outputs = pd.DataFrame(
        [[3.0, 0.0]],
        index=pd.Index(["Output"], name="account"),
        columns=pd.Index(["A", "B"], name="j"),
    )
    with CGEModel(coords={"i": ["a", "b"], "j": ["A", "B"]}) as model:
        Z = cm.Variable("Z", "j")
        P_Z = cm.Variable("P_Z", "j")
        X = cm.Variable("X", ["i", "j"])
        P = cm.Parameter("P", "i")
        a = cm.Parameter("a", ["i", "j"])
        Leontief(
            "Bundle in <dim:j>",
            output=Z,
            output_price=P_Z,
            factors=[X],
            factor_prices=[P],
            factor_shares=[a],
            factor_dim="i",
            output_mask=SymbolicSAM("sam", data=outputs).sel(account="Output").ne(0.0),
        )
        cm.Equation("Bundle target in <dim:j>", Z, 1.0)
    model.compile(functions_to_compile=["root"], use_sparse_matrices=False)
    point = {
        "Z": np.ones(2),
        "P_Z": np.array([1.5, 7.0]),
        "X": np.array([[0.5, 0.0], [0.5, 0.0]]),
        "P": np.array([1.0, 2.0]),
        "a": np.full((2, 2), 0.5),
    }
    x, theta = variable_dict_to_flat_array(point, model.variables, model.parameters)
    zeros = {name: np.zeros_like(value) for name, value in point.items()}

    def column_of_P_Z(sector):
        indicator, _ = variable_dict_to_flat_array(
            {**zeros, "P_Z": np.eye(2)[sector]}, model.variables, model.parameters
        )
        return np.flatnonzero(indicator)[0]

    jacobian = np.asarray(model.f_jac(x, theta))

    np.testing.assert_allclose(model.f_system(x, theta), 0.0, atol=1e-12)
    assert jacobian[:, column_of_P_Z(0)].any()
    assert not jacobian[:, column_of_P_Z(1)].any()


def test_an_absent_dixit_stiglitz_output_zeroes_every_variety():
    with CGEModel(coords={"v": ["a", "b", "c"]}):
        Y = cm.Variable("Y")
        X = cm.Variable("X", dims="v")
        P_Y = cm.Variable("P_Y")
        P_X = cm.Parameter("P_X", dims="v")
        epsilon = cm.Parameter("epsilon")
        equations = DixitStiglitz(
            "Composite good",
            output=Y,
            output_price=P_Y,
            factor=X,
            factor_price=P_X,
            factor_dim="v",
            epsilon=epsilon,
            output_mask=False,
        )
    objects = {"Y": Y, "X": X, "P_Y": P_Y, "P_X": P_X, "epsilon": epsilon}
    point = {
        "Y": 4.0,
        "X": np.zeros(3),
        "P_Y": 3.0,
        "P_X": np.array([1.0, 1.5, 0.7]),
        "epsilon": 2.5,
    }

    for equation in equations:
        np.testing.assert_allclose(
            evaluate_residual(equation, objects, point), 0.0, atol=1e-12, err_msg=equation.name
        )


@pytest.mark.parametrize(
    "output_mask, message",
    [
        (
            lambda: cm.Parameter("active") > 0,
            "mask of Y depends on variables or parameters",
        ),
        (
            lambda: payments_sam().sel(factor="Capital").ne(0.0),
            r"mask of Y has dims \['activity'\], which Y does not have",
        ),
    ],
    ids=["parameter", "extra_dims"],
)
def test_an_invalid_output_mask_is_rejected(output_mask, message):
    with pytest.raises(ValueError, match=message):
        two_factor_block("CES", lambda alpha: [alpha], output_mask=output_mask)


def capital_by_activity_block(block, mask_kind):
    payments = pd.DataFrame(
        [[0.0, 4.0], [5.0, 6.0]],
        index=pd.Index(["Capital", "Labor"], name="factor"),
        columns=pd.Index(["A1", "A2"], name="j"),
    )
    with CGEModel(coords={"j": ["A1", "A2"]}) as model:
        Y, P_Y, K, L = (cm.Variable(name, dims="j") for name in ("Y", "P_Y", "K", "L"))
        alpha, r, w = cm.Parameter("alpha", dims="j"), cm.Parameter("r"), cm.Parameter("w")
        if mask_kind == "constant":
            uses_capital = as_xtensor(np.array([False, True]), dims=("j",))
        else:
            uses_capital = SymbolicSAM("sam", data=payments).sel(factor="Capital").ne(0.0)
        if block == "CES":
            CES(
                "Block",
                output=Y,
                output_price=P_Y,
                factors=[K, L],
                factor_prices=[r, w],
                factor_shares=[alpha],
                tfp=1.0,
                epsilon=0.5,
                factor_mask=[uses_capital, True],
            )
        else:
            CET(
                "Block",
                output=Y,
                output_price=P_Y,
                products=[K, L],
                product_prices=[r, w],
                product_shares=[alpha],
                tfp=1.0,
                omega=2.0,
                product_mask=[uses_capital, True],
            )
        cm.Equation("Output target", Y, 1.0)
    return cm.freeze_data(model) if mask_kind == "frozen" else model


def variety_block(mask_kind):
    purchases = pd.DataFrame(
        [[3.0], [0.0]],
        index=pd.Index(["a", "b"], name="v"),
        columns=pd.Index(["household"], name="buyer"),
    )
    with CGEModel(coords={"v": ["a", "b"]}) as model:
        Y, P_Y = cm.Variable("Y"), cm.Variable("P_Y")
        X = cm.Variable("X", dims="v")
        P_X, alpha = cm.Parameter("P_X", dims="v"), cm.Parameter("alpha", dims="v")
        if mask_kind == "constant":
            has_variety = as_xtensor(np.array([True, False]), dims=("v",))
        else:
            has_variety = SymbolicSAM("sam", data=purchases).sel(buyer="household").ne(0.0)
        DixitStiglitz(
            "Composite good",
            output=Y,
            output_price=P_Y,
            factor=X,
            factor_price=P_X,
            factor_dim="v",
            epsilon=0.5,
            factor_share=alpha,
            factor_mask=has_variety,
        )
        cm.Equation("Output target", Y, 1.0)
    return cm.freeze_data(model) if mask_kind == "frozen" else model


@pytest.mark.parametrize("mask_kind", ["constant", "shared", "frozen"])
@pytest.mark.parametrize(
    "build, point",
    [
        (
            lambda mask_kind: capital_by_activity_block("CES", mask_kind),
            {"K": [0.0, 0.25], "L": [1.0, 0.25], "alpha": [0.0, 0.5], "r": 1.0, "w": 1.0},
        ),
        (
            lambda mask_kind: capital_by_activity_block("CET", mask_kind),
            {"K": [0.0, 0.25], "L": [1.0, 0.25], "alpha": [0.0, 0.5], "r": 1.0, "w": 1.0},
        ),
        (variety_block, {"X": [1.0, 0.0], "P_X": 1.0, "alpha": [1.0, 0.0]}),
    ],
    ids=["CES", "CET", "DixitStiglitz"],
)
def test_a_mask_that_varies_by_element_gives_finite_derivatives(build, point, mask_kind):
    model = build(mask_kind).compile(functions_to_compile=["root"], use_sparse_matrices=False)
    point = {"Y": 1.0, "P_Y": 1.0, **point}
    values = {
        obj.name: np.broadcast_to(point[obj.name], model.get_shape(obj.name))
        for obj in model.variables + model.parameters
    }
    x, theta = variable_dict_to_flat_array(values, model.variables, model.parameters)

    assert np.isfinite(model.f_system(x, theta)).all()
    assert np.isfinite(model.f_jac(x, theta)).all()


def test_calibration_solves_the_shares_given_as_nan_and_keeps_a_masked_share():
    model = cm.freeze_data(capital_by_activity_block("CES", "shared"))
    prices = {"Y": [1.0, 1.0], "r": 1.0, "w": 1.0}
    quantities = model.calibrate({**prices, "alpha": [0.0, 0.5]})

    state = model.calibrate(
        {
            **prices,
            "alpha": [0.0, np.nan],
            **{name: quantities["variables"][name].values for name in ["K", "L", "P_Y"]},
        }
    )

    assert quantities["converged"] and state["converged"]
    np.testing.assert_allclose(state["parameters"]["alpha"], [0.0, 0.5])


@pytest.mark.parametrize("block", ["CES", "CET"])
def test_an_empty_sam_cell_calibrates_to_a_zero_share(block):
    model = two_factor_block(block, lambda alpha: [alpha], factor_mask=empty_capital_cell_mask)

    state = cm.freeze_data(model).calibrate(
        {"Y": 1.0, "P_Y": 1.0, "K": 0.0, "L": 1.0, "r": 1.0, "w": 1.0}
    )

    assert state["converged"]
    np.testing.assert_allclose(state["parameters"]["alpha"], 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "block, relation",
    [
        ("CobbDouglas", "demand for"),
        ("CES", "demand for"),
        ("CET", "supply of"),
        ("Leontief", "demand for"),
    ],
)
def test_the_mask_drops_a_factor_whose_share_is_nonzero(block, relation):
    model = two_factor_block(
        block, lambda alpha: [alpha, 1 - alpha], factor_mask=lambda: [False, True]
    )
    point = {"Y": 1.0, "P_Y": 1.0, "K": 0.5, "L": 1.0, "alpha": 0.3, "r": 2.0, "w": 1.0}
    objects = {name: model[name] for name in point}

    residual = evaluate_residual(model._xtensor_equations[f"Block: {relation} K"], objects, point)

    np.testing.assert_allclose(residual, point["r"] * point["K"])


def test_a_sam_mask_drops_the_varieties_it_marks_absent():
    purchases = pd.DataFrame(
        [[3.0], [0.0]],
        index=pd.Index(["a", "b"], name="v"),
        columns=pd.Index(["household"], name="buyer"),
    )
    with CGEModel(coords={"v": ["a", "b"]}) as model:
        Y, P_Y = cm.Variable("Y"), cm.Variable("P_Y")
        X = cm.Variable("X", dims="v")
        P_X = cm.Parameter("P_X", dims="v")
        sam = SymbolicSAM("sam", data=purchases)
        has_variety = sam.sel(buyer="household").ne(0.0)
        [_, demand] = DixitStiglitz(
            "Composite good",
            output=Y,
            output_price=P_Y,
            factor=X,
            factor_price=P_X,
            factor_dim="v",
            epsilon=2.0,
            factor_mask=has_variety,
        )
    objects = {"Y": Y, "P_Y": P_Y, "X": X, "P_X": P_X}
    point = {"Y": 1.0, "P_Y": 1.0, "X": np.array([1.0, 0.5]), "P_X": np.array([1.0, 2.0])}

    np.testing.assert_allclose(evaluate_residual(demand, objects, point), [0.0, 1.0])


@pytest.mark.parametrize(
    "block, factor_mask, error, message",
    [
        (
            "CES",
            lambda: [cm.Parameter("uses_capital") > 0, True],
            ValueError,
            "mask of K depends on variables or parameters",
        ),
        (
            "CES",
            lambda: [capital_payment_cell(), True],
            ValueError,
            "mask of K has dtype float64, not bool",
        ),
        (
            "CES",
            lambda: [payments_sam().sel(factor="Capital").ne(0.0), True],
            ValueError,
            r"mask of K has dims \['activity'\], which K does not have",
        ),
        (
            "CES",
            lambda: [0.0, True],
            TypeError,
            "mask of K is a float, not a bool or a boolean xtensor",
        ),
        (
            "CES",
            lambda: [True],
            ValueError,
            r"Expected one mask per factor, found 2 factors and 1 mask\.",
        ),
        (
            "CET",
            lambda: [True],
            ValueError,
            r"Expected one mask per product, found 2 products and 1 mask\.",
        ),
    ],
    ids=["parameter", "not_bool", "extra_dims", "float_scalar", "one_short", "one_short_product"],
)
def test_an_invalid_mask_is_rejected(block, factor_mask, error, message):
    with pytest.raises(error, match=message):
        two_factor_block(block, lambda alpha: [alpha], factor_mask=factor_mask)


def test_freeze_data_puts_the_mask_constant_into_the_equations():
    model = two_factor_block("CES", lambda alpha: [alpha], factor_mask=empty_capital_cell_mask)

    def shared_inputs(model):
        residual = model._xtensor_equations["Block: demand for K"].residual
        return [
            variable
            for variable in graph_inputs([residual])
            if isinstance(variable, SharedVariable)
        ]

    assert [variable.name for variable in shared_inputs(model)] == ["sam"]
    assert shared_inputs(cm.freeze_data(model)) == []


def dixit_stiglitz_block():
    with CGEModel(coords={"v": ["a", "b", "c"]}) as model:
        Y = cm.Variable("Y")
        X = cm.Variable("X", dims="v")
        P_Y = cm.Variable("P_Y")
        P_X = cm.Parameter("P_X", dims="v")
        alpha = cm.Parameter("alpha", dims="v")
        A = cm.Parameter("A")
        epsilon = cm.Parameter("epsilon")
        equations = DixitStiglitz(
            "Composite good",
            output=Y,
            output_price=P_Y,
            factor=X,
            factor_price=P_X,
            factor_dim="v",
            epsilon=epsilon,
            tfp=A,
            factor_share=alpha,
        )
    return (
        model,
        equations,
        {"Y": Y, "X": X, "P_Y": P_Y, "P_X": P_X, "alpha": alpha, "A": A, "epsilon": epsilon},
    )


def dixit_stiglitz_unit_cost_point():
    alpha, A, epsilon, P_X, Y = np.array([0.2, 0.5, 0.3]), 1.4, 2.5, np.array([1.0, 1.5, 0.7]), 4.0
    P_Y = (alpha**epsilon * P_X ** (1 - epsilon)).sum() ** (1 / (1 - epsilon)) / A
    X = Y / A * (alpha * P_Y * A / P_X) ** epsilon
    return {"Y": Y, "X": X, "P_Y": P_Y, "P_X": P_X, "alpha": alpha, "A": A, "epsilon": epsilon}


def test_dixit_stiglitz_block_holds_when_the_output_price_is_the_unit_cost():
    model, equations, objects = dixit_stiglitz_block()
    point = dixit_stiglitz_unit_cost_point()

    assert model.unpacked_equation_names == [
        "Composite good",
        "Composite good: demand for X [v=a]",
        "Composite good: demand for X [v=b]",
        "Composite good: demand for X [v=c]",
    ]
    for equation in equations:
        np.testing.assert_allclose(
            evaluate_residual(equation, objects, point), 0.0, atol=1e-12, err_msg=equation.name
        )


def test_dixit_stiglitz_defaults_to_the_elasticity_only_form():
    with CGEModel(coords={"v": ["a", "b", "c"]}):
        Y = cm.Variable("Y")
        X = cm.Variable("X", dims="v")
        P_Y = cm.Variable("P_Y")
        P_X = cm.Parameter("P_X", dims="v")
        epsilon = cm.Parameter("epsilon")
        equations = DixitStiglitz(
            "Composite good",
            output=Y,
            output_price=P_Y,
            factor=X,
            factor_price=P_X,
            factor_dim="v",
            epsilon=epsilon,
        )
    objects = {"Y": Y, "X": X, "P_Y": P_Y, "P_X": P_X, "epsilon": epsilon}
    P_X_value, epsilon_value, Y_value = np.array([1.0, 1.5, 0.7]), 2.5, 4.0
    P_Y_value = (P_X_value ** (1 - epsilon_value)).sum() ** (1 / (1 - epsilon_value))
    point = {
        "Y": Y_value,
        "X": Y_value * (P_Y_value / P_X_value) ** epsilon_value,
        "P_Y": P_Y_value,
        "P_X": P_X_value,
        "epsilon": epsilon_value,
    }

    for equation in equations:
        np.testing.assert_allclose(
            evaluate_residual(equation, objects, point), 0.0, atol=1e-12, err_msg=equation.name
        )


def test_leontief_holds_when_the_output_price_is_the_unit_cost():
    with CGEModel() as model:
        Y, X_1, X_2, P_Y = (cm.Variable(name) for name in ("Y", "X_1", "X_2", "P_Y"))
        P_1, P_2, a_1, a_2 = (cm.Parameter(name) for name in ("P_1", "P_2", "a_1", "a_2"))
        equations = Leontief(
            "Bundle",
            output=Y,
            output_price=P_Y,
            factors=[X_1, X_2],
            factor_prices=[P_1, P_2],
            factor_shares=[a_1, a_2],
        )
    objects = {
        "Y": Y,
        "X_1": X_1,
        "X_2": X_2,
        "P_Y": P_Y,
        "P_1": P_1,
        "P_2": P_2,
        "a_1": a_1,
        "a_2": a_2,
    }
    point = {"Y": 4.0, "P_1": 1.3, "P_2": 0.6, "a_1": 0.25, "a_2": 0.4}
    point |= {
        "X_1": point["a_1"] * point["Y"],
        "X_2": point["a_2"] * point["Y"],
        "P_Y": point["a_1"] * point["P_1"] + point["a_2"] * point["P_2"],
    }

    assert model.equation_names == ["Bundle", "Bundle: demand for X_1", "Bundle: demand for X_2"]
    for equation in equations:
        np.testing.assert_allclose(
            evaluate_residual(equation, objects, point), 0.0, atol=1e-12, err_msg=equation.name
        )


def test_leontief_zero_profit_fails_off_the_unit_cost():
    with CGEModel():
        Y, X_1, X_2, P_Y = (cm.Variable(name) for name in ("Y", "X_1", "X_2", "P_Y"))
        P_1, P_2, a_1, a_2 = (cm.Parameter(name) for name in ("P_1", "P_2", "a_1", "a_2"))
        zero_profit, *_ = Leontief(
            "Bundle",
            output=Y,
            output_price=P_Y,
            factors=[X_1, X_2],
            factor_prices=[P_1, P_2],
            factor_shares=[a_1, a_2],
        )
    objects = {"Y": Y, "X_1": X_1, "X_2": X_2, "P_Y": P_Y, "P_1": P_1, "P_2": P_2}
    point = {"Y": 4.0, "X_1": 1.0, "X_2": 1.6, "P_1": 1.3, "P_2": 0.6}
    unit_cost = 0.25 * point["P_1"] + 0.4 * point["P_2"]

    assert abs(evaluate_residual(zero_profit, objects, point | {"P_Y": unit_cost * 1.1})) > 1e-3


def test_leontief_over_an_input_output_matrix_reproduces_the_model_2_bundle():
    sectors = ["0", "1", "2"]
    with CGEModel(coords={"i": sectors, "j": sectors}):
        X = cm.Variable("X", dims=("i", "j"))
        VC = cm.Variable("VC", dims="i")
        P_VC = cm.Variable("P_VC", dims="i")
        P = cm.Parameter("P", dims="i")
        psi_X = cm.Parameter("psi_X", dims=("i", "j"))
        zero_profit, demand = Leontief(
            "Intermediate bundle",
            output=VC.rename(i="j"),
            output_price=P_VC.rename(i="j"),
            factors=[X],
            factor_prices=[P],
            factor_shares=[psi_X],
            factor_dim="i",
        )
    objects = {"X": X, "VC": VC, "P_VC": P_VC, "P": P, "psi_X": psi_X}
    rng = np.random.default_rng(2)
    point = {
        "X": rng.uniform(1, 2, (3, 3)),
        "VC": rng.uniform(1, 2, 3),
        "P_VC": rng.uniform(1, 2, 3),
        "P": rng.uniform(1, 2, 3),
        "psi_X": rng.uniform(0.1, 0.5, (3, 3)),
    }
    inline_zero_profit = VC * P_VC - (P * X).sum("i").rename(j="i")
    inline_demand = P * X - P * psi_X * VC.rename(i="j")

    for equation, inline in [(zero_profit, inline_zero_profit), (demand, inline_demand)]:
        np.testing.assert_allclose(
            evaluate_residual(equation, objects, point),
            evaluate(inline, objects, point),
            err_msg=equation.name,
        )


def test_leontief_sums_each_factor_over_its_own_input_dim():
    with CGEModel(coords={"i": ["a", "b"], "j": ["a", "b"], "k": ["energy"]}):
        X = cm.Variable("X", dims=("i", "j"))
        X_E = cm.Variable("X_E", dims=("k", "j"))
        VC = cm.Variable("VC", dims="j")
        P_VC = cm.Variable("P_VC", dims="j")
        P = cm.Parameter("P", dims="i")
        P_E = cm.Parameter("P_E", dims="k")
        psi_X = cm.Parameter("psi_X", dims=("i", "j"))
        psi_X_E = cm.Parameter("psi_X_E", dims=("k", "j"))
        zero_profit, *_ = Leontief(
            "Intermediate bundle",
            output=VC,
            output_price=P_VC,
            factors=[X, X_E],
            factor_prices=[P, P_E],
            factor_shares=[psi_X, psi_X_E],
            factor_dim=["i", "k"],
        )
    objects = {"X": X, "X_E": X_E, "VC": VC, "P_VC": P_VC, "P": P, "P_E": P_E}
    rng = np.random.default_rng(3)
    point = {
        "X": rng.uniform(1, 2, (2, 2)),
        "X_E": rng.uniform(1, 2, (1, 2)),
        "VC": rng.uniform(1, 2, 2),
        "P_VC": rng.uniform(1, 2, 2),
        "P": rng.uniform(1, 2, 2),
        "P_E": rng.uniform(1, 2, 1),
    }
    expected = point["P_VC"] * point["VC"] - (
        (point["P"][:, None] * point["X"]).sum(axis=0)
        + (point["P_E"][:, None] * point["X_E"]).sum(axis=0)
    )

    np.testing.assert_allclose(evaluate_residual(zero_profit, objects, point), expected)


def test_leontief_requires_one_factor_dim_per_factor():
    with pytest.raises(ValueError, match="Expected one factor_dim per factor"):
        with CGEModel(coords={"i": ["a"], "j": ["a"]}):
            X = cm.Variable("X", dims=("i", "j"))
            VC = cm.Variable("VC", dims="j")
            P_VC = cm.Variable("P_VC", dims="j")
            P = cm.Parameter("P", dims="i")
            psi_X = cm.Parameter("psi_X", dims=("i", "j"))
            Leontief(
                "Intermediate bundle",
                output=VC,
                output_price=P_VC,
                factors=[X],
                factor_prices=[P],
                factor_shares=[psi_X],
                factor_dim=["i", "j"],
            )


def test_leontief_requires_one_share_per_factor():
    with pytest.raises(
        ValueError, match=r"Expected one share per factor, found 2 factors and 1 share\."
    ):
        with CGEModel():
            Y, X_1, X_2, P_Y = (cm.Variable(name) for name in ("Y", "X_1", "X_2", "P_Y"))
            P_1, P_2, a_1 = (cm.Parameter(name) for name in ("P_1", "P_2", "a_1"))
            Leontief(
                "Bundle",
                output=Y,
                output_price=P_Y,
                factors=[X_1, X_2],
                factor_prices=[P_1, P_2],
                factor_shares=[a_1],
            )


def test_helpers_reject_factors_that_are_not_model_objects():
    with pytest.raises(ValueError, match=r"Factors at positions \[0\] have no name"):
        with CGEModel(coords={"i": ["a", "b"], "j": ["a", "b"]}):
            X = cm.Variable("X", dims=("i", "j"))
            VC = cm.Variable("VC", dims="i")
            P_VC = cm.Variable("P_VC", dims="i")
            P = cm.Parameter("P", dims="j")
            psi_X = cm.Parameter("psi_X", dims=("i", "j"))
            Leontief(
                "Bundle",
                output=VC,
                output_price=P_VC,
                factors=[X.rename(i="j", j="i")],
                factor_prices=[P],
                factor_shares=[psi_X.rename(i="j", j="i")],
                factor_dim="j",
            )


def test_a_name_clash_leaves_the_model_unchanged():
    with CGEModel() as model:
        Y, K, L, P = (cm.Variable(name) for name in ("Y", "K", "L", "P"))
        r, w, alpha = (cm.Parameter(name) for name in ("r", "w", "alpha"))
        cm.Equation("Production: demand for L", L, 1.0)

        with pytest.raises(ValueError, match="already taken or repeated"):
            CobbDouglas(
                "Production",
                output=Y,
                output_price=P,
                factors=[K, L],
                factor_prices=[r, w],
                factor_shares=[alpha],
                tfp=1.0,
            )

    assert model.equation_names == ["Production: demand for L"]


def test_helpers_register_on_an_explicit_model_in_order():
    model = CGEModel()
    Y, K, L, P = (cm.Variable(name, model=model) for name in ("Y", "K", "L", "P"))
    r, w, alpha = (cm.Parameter(name, model=model) for name in ("r", "w", "alpha"))

    equations = CobbDouglas(
        "Production",
        output=Y,
        output_price=P,
        factors=[K, L],
        factor_prices=[r, w],
        factor_shares=[alpha],
        tfp=1.0,
        model=model,
    )

    assert list(equations) == model.equations
    assert [equation.name for equation in model.equations] == model.equation_names


def test_cobb_douglas_with_one_factor_and_no_share_uses_a_share_of_one():
    with CGEModel():
        Y, K, P = (cm.Variable(name) for name in ("Y", "K", "P"))
        r, A = (cm.Parameter(name) for name in ("r", "A"))
        production, demand = CobbDouglas(
            "Production",
            output=Y,
            output_price=P,
            factors=[K],
            factor_prices=[r],
            factor_shares=[],
            tfp=A,
        )
    objects = {"Y": Y, "K": K, "P": P, "r": r, "A": A}
    point = {"Y": 6.0, "K": 3.0, "A": 2.0, "P": 1.5, "r": 3.0}

    np.testing.assert_allclose(evaluate_residual(production, objects, point), 0.0)
    np.testing.assert_allclose(evaluate_residual(demand, objects, point), 0.0)


@pytest.mark.parametrize(
    "factor_dim, message",
    [
        (None, r"has dims \['i'\] that the output does not; pass them as its factor_dim"),
        ("k", "Factor X has no dim 'k' to sum over"),
    ],
    ids=["forgotten", "wrong_dim"],
)
def test_leontief_rejects_factor_costs_with_dims_the_output_lacks(factor_dim, message):
    with pytest.raises(ValueError, match=message):
        with CGEModel(coords={"i": ["a", "b"], "j": ["a", "b"], "k": ["energy"]}):
            X = cm.Variable("X", dims=("i", "j"))
            VC = cm.Variable("VC", dims="j")
            P_VC = cm.Variable("P_VC", dims="j")
            P = cm.Parameter("P", dims="i")
            psi_X = cm.Parameter("psi_X", dims=("i", "j"))
            Leontief(
                "Bundle",
                output=VC,
                output_price=P_VC,
                factors=[X],
                factor_prices=[P],
                factor_shares=[psi_X],
                factor_dim=factor_dim,
            )


def test_dixit_stiglitz_rejects_an_output_indexed_by_the_varieties():
    with pytest.raises(ValueError, match="output has the factor dim 'v'"):
        with CGEModel(coords={"v": ["a", "b"]}):
            Y = cm.Variable("Y", dims="v")
            X = cm.Variable("X", dims="v")
            P_Y = cm.Variable("P_Y")
            P_X = cm.Parameter("P_X", dims="v")
            DixitStiglitz(
                "Composite good",
                output=Y,
                output_price=P_Y,
                factor=X,
                factor_price=P_X,
                factor_dim="v",
                factor_share=1.0,
                tfp=1.0,
                epsilon=2.0,
            )


def absent_sector_model():
    output_value = pd.DataFrame(
        [[2.0, 0.0]],
        index=pd.Index(["Output"], name="account"),
        columns=pd.Index(["Agr", "Nuc"], name="sector"),
    )
    with CGEModel(coords={"sector": ["Agr", "Nuc"]}) as model:
        Y = cm.Variable("Y", "sector")
        P_Y = cm.Variable("P_Y", "sector")
        K = cm.Variable("K", "sector")
        L = cm.Variable("L", "sector")
        Y_bar = cm.Parameter("Y_bar", "sector")
        alpha = cm.Parameter("alpha", "sector")
        r = cm.Parameter("r")
        w = cm.Parameter("w")
        CES(
            "Output of <dim:sector>",
            output=Y,
            output_price=P_Y,
            factors=[K, L],
            factor_prices=[r, w],
            factor_shares=[alpha],
            tfp=1.0,
            epsilon=0.5,
            output_mask=SymbolicSAM("sam", data=output_value).sel(account="Output").ne(0.0),
        )
        cm.Equation("Demand for <dim:sector>", Y, Y_bar)
    return model


@pytest.mark.parametrize(
    "solver",
    [{"use_path_approximation": False}, {"use_optimizer": False, "n_path_steps": 20}],
    ids=["root", "path"],
)
def test_a_shock_solves_when_a_sector_is_absent_from_the_data(solver):
    model = absent_sector_model()
    state = model.calibrate(
        {
            "Y": np.array([1.0, 0.0]),
            "K": np.array([1.0, 0.0]),
            "L": np.array([1.0, 0.0]),
            "P_Y": np.array([np.nan, 1.0]),
            "alpha": np.array([np.nan, 0.5]),
            "r": 1.0,
            "w": 1.0,
        }
    )

    result = model.simulate(
        state,
        final_values={"Y_bar": np.array([2.0, 0.0])},
        progressbar=False,
        verbose=False,
        **solver,
    )
    final = result["path" if solver.get("use_optimizer") is False else "optimizer"]["variables"]

    np.testing.assert_allclose(state["parameters"]["alpha"], [0.5, 0.5])
    np.testing.assert_allclose(final["Y"].isel(step=-1), [2.0, 0.0], atol=1e-8)
    np.testing.assert_allclose(final["P_Y"].isel(step=-1), [2.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(final["K"].isel(step=-1), [2.0, 0.0], atol=1e-8)
