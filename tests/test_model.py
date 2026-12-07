import copy
import logging
import pickle

import numpy as np
import pandas as pd
import pytensor.xtensor.math as pxm
import pytest
import xarray as xr
import xarray.testing as xr_testing

from pytensor.graph import rewrite_graph
from pytensor.graph.traversal import explicit_graph_inputs, graph_inputs, io_toposort
from pytensor.xtensor import as_xtensor

from cge_modeling import UMFPACK, CGEModel, SuperLU
from cge_modeling import model as cm
from cge_modeling.base.utilities import variable_dict_to_flat_array
from cge_modeling.compile.cache import clear_compile_cache, compile_cache_info
from cge_modeling.compile.pytensor import xtensor_cge_primitives_to_pytensor
from cge_modeling.tools.output_tools import datatree_to_value_dict
from cge_modeling.tools.sam_estimation import SymbolicSAM
from tests.utilities.models import (
    build_model_1,
    build_model_2,
    build_model_3,
    build_model_4,
    build_model_5,
    calibrate_model_1,
    calibrate_model_2,
    calibrate_model_3,
    calibrate_model_4,
    calibrate_model_5,
    load_and_cache_model,
    model_1_data,
    model_2_data,
    model_3_data,
    model_4_data,
    model_5_data,
)


def evaluate(xtensor, values):
    """Evaluate ``xtensor`` given values for model objects, which lowering replaces by their tensors."""
    lowered = rewrite_graph(xtensor.values, include=("lower_xtensor",))
    return lowered.eval({obj.owner.inputs[0]: value for obj, value in values.items()})


@pytest.mark.parametrize(
    "build, calibrate, data",
    [
        (build_model_1, calibrate_model_1, model_1_data),
        (build_model_2, calibrate_model_2, model_2_data),
    ],
    ids=["model_1", "model_2"],
)
def test_context_built_model_residuals_vanish_at_the_calibrated_point(build, calibrate, data):
    model = build()
    calibrated = calibrate(**data)

    for equation in model.equations:
        lowered = rewrite_graph(equation.residual.values, include=("lower_xtensor",))
        inputs = {
            tensor: np.asarray(calibrated[tensor.name], dtype=float)
            for tensor in explicit_graph_inputs([lowered])
        }
        np.testing.assert_allclose(lowered.eval(inputs), 0.0, atol=1e-8, err_msg=equation.name)


@pytest.mark.parametrize(
    "build, calibrate, data",
    [
        (build_model_1, calibrate_model_1, model_1_data),
        (build_model_2, calibrate_model_2, model_2_data),
    ],
    ids=["model_1", "model_2"],
)
@pytest.mark.parametrize(
    "optimizer_mode, optimizer_kwargs",
    [("root", {}), ("minimize", {"tol": 1e-14})],
    ids=["root", "minimize"],
)
def test_labor_supply_shock_reaches_an_equilibrium(
    build, calibrate, data, optimizer_mode, optimizer_kwargs
):
    model = build()
    calibrated = calibrate(**data)

    result = model.simulate(
        calibrated,
        final_delta_pct={"L_s": 0.5},
        n_path_steps=100,
        optimizer_mode=optimizer_mode,
        verbose=False,
        **optimizer_kwargs,
    )
    final = {
        name: values.values
        for group in ("variables", "parameters")
        for name, values in result["optimizer"][group].dataset.isel(step=-1).data_vars.items()
    }
    x, theta = variable_dict_to_flat_array(final, model.variables, model.parameters)

    assert result["optimizer_result"].converged
    np.testing.assert_allclose(final["L_s"], 0.5 * calibrated["L_s"])
    np.testing.assert_allclose(model.f_system(x, theta), 0.0, atol=1e-8)


def test_value_form_demands_keep_the_walrasian_residual_at_zero_along_the_path():
    context_model = build_model_1()
    calibrated = calibrate_model_1(**model_1_data)
    scenario = {
        "final_delta_pct": {"L_s": 0.5},
        "n_path_steps": 25,
        "optimizer_mode": "root",
        "verbose": False,
    }

    context_path = context_model.simulate(calibrated, **scenario)["path"]["variables"].dataset

    np.testing.assert_allclose(context_path["resid"], 0.0, atol=1e-9)


def test_model_3_is_square_and_holds_at_the_calibrated_point():
    model = build_model_3()
    calibrated = calibrate_model_3(**model_3_data)

    assert model.n_variables == model.n_equations == 39
    np.testing.assert_allclose(calibrated["gamma"].sum() + calibrated["gamma_E"].sum(), 1.0)
    for equation in model.equations:
        lowered = rewrite_graph(equation.residual.values, include=("lower_xtensor",))
        inputs = {
            tensor: np.asarray(calibrated[tensor.name], dtype=float)
            for tensor in explicit_graph_inputs([lowered])
        }
        np.testing.assert_allclose(lowered.eval(inputs), 0.0, atol=1e-10, err_msg=equation.name)


def test_model_3_labor_supply_shock_clears_every_market():
    model = build_model_3()
    calibrated = calibrate_model_3(**model_3_data)

    result = model.simulate(
        calibrated, final_delta_pct={"L_s": 1.1}, n_path_steps=200, verbose=False
    )
    root = result["optimizer"]["variables"].dataset.isel(step=-1, drop=True)
    path = result["path"]["variables"].dataset.isel(step=-1, drop=True)

    assert result["optimizer_result"].converged
    np.testing.assert_allclose(float(root["resid"]), 0.0, atol=1e-8)
    np.testing.assert_allclose(root["P"].sel(i="agriculture"), 1.0)
    np.testing.assert_allclose(
        float(root["L_d"].sum() + root["L_d_E"].sum()), 1.1 * calibrated["L_s"]
    )
    assert float(root["w"]) < 1.0 < float(root["r"])
    xr_testing.assert_allclose(path.drop_vars("resid"), root.drop_vars("resid"), rtol=1e-4)


@pytest.mark.parametrize("closure", ["savings_driven", "fixed_investment"])
def test_model_4_is_square_and_holds_at_the_calibrated_point(closure):
    model = build_model_4(closure=closure)
    calibrated = calibrate_model_4(**model_4_data)

    assert model.n_variables == model.n_equations == 19
    for equation in model.equations:
        lowered = rewrite_graph(equation.residual.values, include=("lower_xtensor",))
        inputs = {
            tensor: np.asarray(calibrated[tensor.name], dtype=float)
            for tensor in explicit_graph_inputs([lowered])
        }
        np.testing.assert_allclose(lowered.eval(inputs), 0.0, atol=1e-12, err_msg=equation.name)


def test_model_4_calibration_reproduces_the_published_base_year():
    calibrated = calibrate_model_4(**model_4_data)
    published = {
        "at": 2.22,
        "bt": 0.77,
        "aq": 1.97,
        "bq": 0.38,
        "E": 0.33,
        "M": 0.50,
        "Ds": 0.67,
        "Qs": 1.18,
        "Tax": 0.20,
        "Y": 1.13,
        "S": 0.27,
        "Cn": 0.83,
        "Pt": 1.08,
        "ts": 0.08,
        "Z": 0.25,
        "Sg": -0.01,
    }

    for name, value in published.items():
        np.testing.assert_allclose(calibrated[name], value, atol=0.005, err_msg=name)


def test_model_4_doubling_the_exchange_rate_doubles_prices_and_leaves_quantities():
    model = build_model_4(closure="savings_driven")
    calibrated = calibrate_model_4(**model_4_data)

    result = model.simulate(
        calibrated, final_values={"Er": 2.0}, n_path_steps=10, optimizer_mode="root", verbose=False
    )
    root = result["optimizer"]["variables"].dataset.isel(step=-1, drop=True)

    assert result["optimizer_result"].converged
    for name in ["E", "M", "Ds", "Dd", "Qs", "Qd", "Cn", "Z"]:
        np.testing.assert_allclose(float(root[name]), calibrated[name], rtol=1e-8, err_msg=name)
    for name in ["Pe", "Pm", "Pd", "Pt", "Px", "Pq", "Tax", "Y", "S", "Sg"]:
        np.testing.assert_allclose(float(root[name]), 2 * calibrated[name], rtol=1e-8, err_msg=name)


def test_model_4_tariff_cut_reproduces_the_published_sales_tax_increase():
    model = build_model_4(closure="fixed_investment")
    calibrated = calibrate_model_4(**model_4_data)
    published = {
        "E": 0.33,
        "M": 0.51,
        "Ds": 0.67,
        "Dd": 0.67,
        "Qs": 1.18,
        "Qd": 1.18,
        "Tax": 0.19,
        "Y": 1.10,  # Table 6.9 prints 0.10; its Cur/Base ratio of 0.97 on a base of 1.13 gives 1.10.
        "S": 0.26,
        "Cn": 0.83,
        "Pm": 0.93,
        "Pe": 1.00,
        "Pt": 1.05,
        "Pq": 0.95,
        "Px": 0.97,
        "Pd": 0.96,
        "ts": 0.11,
        "Sg": -0.01,
    }

    result = model.simulate(
        calibrated, final_values={"tm": 0.05}, n_path_steps=50, optimizer_mode="root", verbose=False
    )
    root = result["optimizer"]["variables"].dataset.isel(step=-1, drop=True)

    assert result["optimizer_result"].converged
    for name, value in published.items():
        np.testing.assert_allclose(float(root[name]), value, atol=0.005, err_msg=name)


def residuals_at_random_point(model):
    rng = np.random.default_rng(seed=0)
    point = {
        name: rng.uniform(0.5, 1.5) for name in sorted(model.variable_names + model.parameter_names)
    }
    residuals = {}
    for equation in model.equations:
        lowered = rewrite_graph(equation.residual.values, include=("lower_xtensor",))
        residuals[equation.name] = lowered.eval(
            {tensor: point[tensor.name] for tensor in explicit_graph_inputs([lowered])}
        )
    return residuals


def test_copy_is_an_independent_uncompiled_model_with_the_same_equations():
    model = build_model_4(closure="savings_driven")
    expected = residuals_at_random_point(model)

    for clone in [model.copy(), copy.copy(model), copy.deepcopy(model)]:
        assert clone["Z"] is not model["Z"]
        assert clone.variable_names == model.variable_names
        assert clone.parameter_names == model.parameter_names
        assert clone.f_system is None

        actual = residuals_at_random_point(clone)
        for name in model.equation_names:
            np.testing.assert_allclose(actual[name], expected[name], err_msg=name)

    with model.copy() as clone:
        cm.Variable("extra")
    assert "extra" not in model.variable_names


def test_reassign_roles_matches_the_model_built_with_those_roles():
    savings_driven = build_model_4(closure="savings_driven")
    fixed_investment = build_model_4(closure="fixed_investment")

    swapped = savings_driven.copy().reassign_roles(to_parameters=["Z"], to_variables=["ts"])

    assert sorted(swapped.variable_names) == sorted(fixed_investment.variable_names)
    assert sorted(swapped.parameter_names) == sorted(fixed_investment.parameter_names)
    assert "Z" in savings_driven.variable_names

    expected = residuals_at_random_point(fixed_investment)
    actual = residuals_at_random_point(swapped)
    for name in fixed_investment.equation_names:
        np.testing.assert_allclose(actual[name], expected[name], err_msg=name)


def test_reassign_roles_discards_the_compiled_functions():
    with CGEModel() as model:
        x = cm.Variable("x")
        a = cm.Parameter("a")
        cm.Equation("x equation", x, a)
    model.compile(functions_to_compile="root")

    model.reassign_roles(to_parameters=["x"], to_variables=["a"])

    assert model.f_system is None
    assert model.variable_names == ["a"]
    assert model.parameter_names == ["x"]


@pytest.mark.parametrize(
    "to_parameters, to_variables, message",
    [
        (["ts"], [], r"Only variables can become parameters, and \['ts'\] are not variables"),
        ([], ["Z"], r"Only parameters can become variables, and \['Z'\] are not parameters"),
        (["Z"], [], r"would not be square: \['Z'\] have 1 entries, but \[\] have 0"),
        (["Z", "Z"], ["ts", "tm"], r"reassigned once, and \['Z'\] appear more than once"),
    ],
    ids=["parameter_to_parameter", "variable_to_variable", "unequal_entries", "repeated_name"],
)
def test_reassign_roles_rejects_an_invalid_reassignment_and_leaves_the_model_unchanged(
    to_parameters, to_variables, message
):
    model = build_model_4(closure="savings_driven")
    variable_names = model.variable_names

    with pytest.raises(ValueError, match=message):
        model.reassign_roles(to_parameters=to_parameters, to_variables=to_variables)
    assert model.variable_names == variable_names


def test_reassign_roles_accepts_single_names():
    model = build_model_4(closure="savings_driven")

    model.reassign_roles(to_parameters="Z", to_variables="ts")

    assert "ts" in model.variable_names
    assert "Z" in model.parameter_names


def test_reassigned_indexed_parameter_is_solved_for():
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        C = cm.Variable("C", dims="i")
        S = cm.Variable("S")
        Y = cm.Parameter("Y")
        s = cm.Parameter("s")
        g = cm.Parameter("g", dims="i")
        cm.Equation("Saving", S, s * Y)
        cm.Equation("Consumption", C, g * (1 - s) * Y)
    benchmark = {
        "C": np.array([3.0, 6.0]),
        "S": 1.0,
        "Y": 10.0,
        "s": 0.1,
        "g": np.array([1 / 3, 2 / 3]),
    }

    model.reassign_roles(to_parameters="C", to_variables="g").compile()
    result = model.simulate(
        initial_state=benchmark, final_values={"C": np.array([4.5, 4.5])}, progressbar=False
    )

    assert result["optimizer_result"].converged
    np.testing.assert_allclose(result["optimizer"]["variables"]["g"].isel(step=-1), [0.5, 0.5])


def test_reassign_roles_counts_the_entries_of_indexed_objects():
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        S = cm.Variable("S")
        g = cm.Parameter("g", dims="i")
        cm.Equation("Saving", S, g.sum())

    with pytest.raises(ValueError, match=r"\['S'\] have 1 entries, but \['g'\] have 2"):
        model.reassign_roles(to_parameters="S", to_variables="g")


def test_model_5_is_square_and_holds_at_the_calibrated_point():
    model = build_model_5()
    calibrated = calibrate_model_5(**model_5_data)

    assert model.n_variables == model.n_equations == 59
    for equation in model.equations:
        lowered = rewrite_graph(equation.residual.values, include=("lower_xtensor",))
        inputs = {
            tensor: np.asarray(calibrated[tensor.name], dtype=float)
            for tensor in explicit_graph_inputs([lowered])
        }
        np.testing.assert_allclose(lowered.eval(inputs), 0.0, atol=1e-12, err_msg=equation.name)


def test_model_5_calibration_reproduces_the_published_parameters():
    calibrated = calibrate_model_5(**model_5_data)
    manufactures_productivity = calibrated["A"][1] / calibrated["psi_VA"][1]
    primaries_productivity = calibrated["A"][0] / calibrated["psi_VA"][0]

    np.testing.assert_allclose(calibrated["a"][0, 1], 4 / 35)
    np.testing.assert_allclose(calibrated["t"][1], 1 / 35)
    np.testing.assert_allclose(calibrated["alpha"][1], 5 / 7)
    np.testing.assert_allclose(calibrated["tau"], 2 / 46)
    np.testing.assert_allclose(calibrated["theta"][0], 2 / 51)
    np.testing.assert_allclose(calibrated["theta_G"], 4 / 51)
    np.testing.assert_allclose(manufactures_productivity, 35 * 10 ** (-5 / 7) * 4 ** (-2 / 7))
    np.testing.assert_allclose(primaries_productivity, 8 * 4 ** (-4 / 5))


def test_model_5_abolishing_the_manufactures_tax_clears_every_market():
    model = build_model_5()
    calibrated = calibrate_model_5(**model_5_data)
    tax_rates = calibrated["t"] * np.array([1.0, 0.0, 1.0])

    result = model.simulate(
        calibrated,
        final_values={"t": tax_rates},
        n_path_steps=20,
        optimizer_mode="root",
        verbose=False,
    )
    root = result["optimizer"]["variables"].dataset.isel(step=-1, drop=True)
    path = result["path"]["variables"].dataset.isel(step=-1, drop=True)
    P = root["P"]
    price_index = float(
        (calibrated["theta"] * P).sum()
        + calibrated["theta_M"] * root["P_M"]
        + calibrated["theta_I"] * root["P_I"]
        + calibrated["theta_G"] * root["P_G"]
    )

    assert result["optimizer_result"].converged
    np.testing.assert_allclose(float(root["resid"]), 0.0, atol=1e-10)
    np.testing.assert_allclose(float(path["resid"]), 0.0, atol=1e-10)
    np.testing.assert_allclose(price_index, 1.0)
    np.testing.assert_allclose(float(root["K_d"].sum()), calibrated["K_s"])
    assert float(P.sel(i="manufactures")) < min(
        float(P.sel(i="primaries")), float(P.sel(i="services"))
    )
    assert float(root["T"]) < calibrated["T"]


@pytest.mark.parametrize(
    "build, calibrate, data, unknown",
    [
        (
            build_model_1,
            calibrate_model_1,
            model_1_data,
            ["Y", "L_d", "K_d", "C", "income", "resid", "alpha", "A"],
        ),
        (
            build_model_2,
            calibrate_model_2,
            model_2_data,
            ["U", "psi_VA", "psi_VC", "psi_X", "alpha", "A", "gamma"],
        ),
        (
            build_model_3,
            calibrate_model_3,
            model_3_data,
            [
                "psi_VA",
                "psi_VC",
                "psi_X",
                "psi_X_EN",
                "alpha",
                "A",
                "psi_VA_E",
                "psi_VC_E",
                "psi_X_E",
                "alpha_E",
                "A_E",
                "gamma",
                "gamma_E",
            ],
        ),
        (
            lambda: build_model_4(closure="savings_driven"),
            calibrate_model_4,
            model_4_data,
            ["wm", "we", "sy", "B", "at", "bt", "aq", "bq"],
        ),
    ],
    ids=["model_1", "model_2", "model_3", "model_4"],
)
def test_calibrate_recovers_the_hand_written_calibration(build, calibrate, data, unknown):
    model = build()
    expected = calibrate(**data)
    given = {
        name: expected[name]
        for name in [*model.variable_names, *model.parameter_names]
        if name not in unknown
    }

    state = model.calibrate(data=given)

    assert state["converged"].item()
    calibrated = datatree_to_value_dict(state)
    for name, value in calibrated.items():
        np.testing.assert_allclose(value, expected[name], rtol=1e-10, atol=1e-12)


def test_calibrate_flags_data_that_disagree_with_the_model():
    model = build_model_1()
    expected = calibrate_model_1(**model_1_data)

    state = model.calibrate(data={**model_1_data, "w": 1.0, "C": 1.1 * expected["C"]})

    assert not state["converged"].item()


def test_simulate_starts_from_the_calibration_of_an_indexed_model():
    with CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
        Y = cm.Variable("Y", dims="sector")
        L = cm.Parameter("L", dims="sector")
        A = cm.Parameter("A", dims="sector")
        cm.Equation("Production", Y, A * L)

    state = model.calibrate({"Y": np.array([100.0, 200.0]), "L": np.array([50.0, 40.0])})
    result = model.simulate(
        initial_state=state,
        final_delta_pct={"A": 1.1},
        use_path_approximation=False,
        progressbar=False,
    )

    np.testing.assert_allclose(result["optimizer"]["variables"]["Y"].isel(step=-1), [110.0, 220.0])


def test_simulate_returns_one_tree_with_the_path_and_the_optimizer_result():
    with CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
        Y = cm.Variable("Y", dims="sector")
        L = cm.Parameter("L", dims="sector")
        A = cm.Parameter("A", dims="sector")
        cm.Equation("Production", Y, A * L)
    state = {"Y": np.array([100.0, 200.0]), "L": np.array([50.0, 40.0]), "A": np.array([2.0, 5.0])}

    result = model.simulate(
        initial_state=state, final_delta_pct={"A": 1.1}, n_path_steps=10, progressbar=False
    )

    assert set(result.children) == {"path", "optimizer", "optimizer_result"}
    assert result["optimizer_result"].converged.item()
    assert list(result["optimizer_result"].fun.unpacked_equation) == model.unpacked_equation_names
    assert set(result["optimizer"]["variables"].dataset.dims) == {"step", "sector"}


def test_simulate_compiles_the_functions_a_later_call_needs():
    with CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
        Y = cm.Variable("Y", dims="sector")
        L = cm.Parameter("L", dims="sector")
        A = cm.Parameter("A", dims="sector")
        cm.Equation("Production", Y, A * L)
    state = {"Y": np.array([100.0, 200.0]), "L": np.array([50.0, 40.0]), "A": np.array([2.0, 5.0])}

    model.simulate(
        initial_state=state,
        final_delta_pct={"A": 1.1},
        use_path_approximation=False,
        progressbar=False,
    )
    result = model.simulate(
        initial_state=state,
        final_delta_pct={"A": 1.1},
        use_optimizer=False,
        n_path_steps=10,
        progressbar=False,
    )

    np.testing.assert_allclose(result["path"]["variables"]["Y"].isel(step=-1), [110.0, 220.0])


def test_simulate_keeps_the_settings_of_the_last_compile():
    with CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
        Y = cm.Variable("Y", dims="sector")
        L = cm.Parameter("L", dims="sector")
        A = cm.Parameter("A", dims="sector")
        cm.Equation("Production", Y, A * L)
    state = {"Y": np.array([100.0, 200.0]), "L": np.array([50.0, 40.0]), "A": np.array([2.0, 5.0])}
    model.compile(functions_to_compile="root", use_sparse_matrices=True)

    model.simulate(
        initial_state=state,
        final_delta_pct={"A": 1.1},
        n_path_steps=10,
        progressbar=False,
    )

    assert model.f_sparse_system_and_jac is not None
    assert model.f_path is not None


def test_calibrate_without_data_names_the_entries_no_equation_determines():
    model = build_model_1()

    with pytest.raises(ValueError, match="No equation determines"):
        model.calibrate()


def test_equation_table_shows_the_latex_of_context_built_equations(monkeypatch):
    shown = {}
    monkeypatch.setattr("cge_modeling.base.cge.display_table", shown.update)
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        P = cm.Variable("P", dims="i")
        P_bar = cm.Parameter("P_bar", latex_name=r"\bar{P}")
        cm.Equation("Price of <dim:i>", P, P_bar)

    model.equation_table()

    assert shown[""] == [1]
    assert shown["Name"] == ["Price of i"]
    assert [equation.data for equation in shown["Equation"]] == [r"P_{i} = \bar{P}"]


def test_summary_shows_the_symbols_and_descriptions_of_the_requested_objects(monkeypatch):
    shown = {}
    monkeypatch.setattr("cge_modeling.base.cge.display_table", shown.update)
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        P = cm.Variable("P", dims="i", description="Price of <dim:i>")
        P_bar = cm.Parameter("P_bar", description="Reference price")
        cm.Equation("Price of <dim:i>", P, P_bar)

    model.summary("variables")

    assert [symbol.name for symbol in shown["Symbol"]] == ["P"]
    assert shown["Description"] == ["Price of i"]


def test_check_for_equilibrium_names_the_failing_elements_of_a_context_built_model(caplog):
    with CGEModel(coords={"i": ["Agriculture", "Industry"]}) as model:
        P = cm.Variable("P", dims="i")
        P_bar = cm.Parameter("P_bar")
        cm.Equation("Price of <dim:i>", P, P_bar)
    model.compile(functions_to_compile=("root",))

    with caplog.at_level(logging.INFO, logger="cge_modeling"):
        model.check_for_equilibrium({"P": np.array([1.0, 3.0]), "P_bar": 1.0})

    assert "Equilibrium not found" in caplog.text
    assert "Price of Industry" in caplog.text
    assert "Price of Agriculture" not in caplog.text


def test_equation_repeating_an_existing_element_name_raises():
    with pytest.raises(ValueError, match=r"repeats existing equation element names \['Price a'\]"):
        with CGEModel(coords={"i": ["a", "b"]}):
            P = cm.Variable("P", dims="i")
            cm.Equation("Price <dim:i>", P, 1.0)
            cm.Equation("Price a", P.sel(i="a"), 1.0)


def test_equation_residual_is_lhs_minus_rhs_in_coords_dim_order():
    with CGEModel(coords={"i": ["a", "b"], "j": ["x", "y", "z"]}):
        w = cm.Variable("w", dims="j")
        m = cm.Parameter("m", dims=("i", "j"))
        broadcast = cm.Equation("broadcast", w, m)

    m_values = np.arange(6.0).reshape(2, 3)
    w_values = np.array([10.0, 20.0, 30.0])
    residual = evaluate(broadcast.residual, {w: w_values, m: m_values})

    assert broadcast.residual.type.dims == ("i", "j")
    np.testing.assert_allclose(residual, w_values - m_values)


def test_equation_built_with_double_equals_raises():
    with pytest.raises(TypeError, match="`==` does not build equations"):
        with CGEModel(coords={"i": ["a", "b"]}):
            P = cm.Variable("P", dims="i")
            Q = cm.Variable("Q", dims="i")
            cm.Equation("clearing", P * 2 == Q, 0.0)


def test_object_registration_needs_an_active_model():
    with pytest.raises(RuntimeError, match="No active model"):
        cm.Variable("Y")


@pytest.mark.parametrize(
    "register, message",
    [
        (
            lambda: cm.Parameter("Y"),
            "already has a variable, parameter, data or deterministic named 'Y'",
        ),
        (lambda: cm.Variable("Z", dims="k"), r"dims \['k'\] that are not in the model coords"),
        (lambda: cm.Variable("i"), "'i' conflicts with an existing dimension name"),
    ],
    ids=["duplicate_name", "unknown_dim", "dim_name"],
)
def test_invalid_object_registration_raises(register, message):
    with pytest.raises(ValueError, match=message):
        with CGEModel(coords={"i": ["a"]}):
            cm.Variable("Y")
            register()


@pytest.mark.parametrize(
    "lhs, rhs, message",
    [
        (
            lambda P: P.rename(i="k"),
            lambda P: 1.0,
            r"dims \['k'\] that are not in the model coords",
        ),
        (lambda P: 1.0, lambda P: 2.0, "uses no variables or parameters of the model"),
    ],
    ids=["unknown_dim", "no_model_objects"],
)
def test_invalid_equation_raises(lhs, rhs, message):
    with pytest.raises(ValueError, match=message):
        with CGEModel(coords={"i": ["a", "b"]}):
            P = cm.Variable("P", dims="i")
            cm.Equation("bad", lhs(P), rhs(P))


def test_equation_using_another_models_object_raises():
    with pytest.raises(ValueError, match="uses inputs that are not objects of this model"):
        with CGEModel():
            outer_variable = cm.Variable("outer_variable")
            with CGEModel():
                inner_variable = cm.Variable("inner_variable")
                cm.Equation("inner", inner_variable, outer_variable)


def test_model_can_be_built_across_several_blocks():
    model = CGEModel(coords={"i": ["a", "b"]})

    with model:
        P = cm.Variable("P", dims="i")
    with model:
        cm.Equation("prices", P, 1.0)

    assert model.n_variables == model.n_equations == 2


def test_objects_register_on_an_explicit_model_outside_a_block():
    model = CGEModel(coords={"i": ["a", "b"]})

    P = cm.Variable("P", dims="i", model=model)
    cm.Equation("prices", P, 1.0, model=model)

    assert model.variable_names == ["P"]
    assert model.equation_names == ["prices"]


def test_registered_objects_are_retrievable_by_name():
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        P = cm.Variable("P", dims="i")

    assert model["P"] is P
    with pytest.raises(
        KeyError, match="'Q' is not a variable, parameter, data or deterministic registered"
    ):
        model["Q"]


def test_reentering_a_model_inside_its_own_block_keeps_it_active():
    with CGEModel() as model:
        with model:
            x = cm.Variable("x")
        cm.Equation("x equation", x, 1.0)

    assert model.n_variables == model.n_equations == 1
    assert model.equation_names == ["x equation"]


def test_nested_contexts_register_on_the_innermost_model():
    with CGEModel() as outer:
        with CGEModel() as inner:
            cm.Variable("inner_variable")
        cm.Variable("outer_variable")

    assert inner.variable_names == ["inner_variable"]
    assert outer.variable_names == ["outer_variable"]


def test_deterministics_are_evaluated_at_every_step_of_the_path():
    with CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
        Y = cm.Variable("Y", dims="sector")
        L = cm.Parameter("L", dims="sector")
        A = cm.Parameter("A", dims="sector")
        cm.Equation("Production", Y, A * L)
    state = {"Y": np.array([100.0, 200.0]), "L": np.array([50.0, 40.0]), "A": np.array([2.0, 5.0])}

    result = model.simulate(
        initial_state=state,
        final_delta_pct={"A": 1.1},
        n_path_steps=10,
        solve_every=5,
        progressbar=False,
    )

    with model.copy() as extended:
        cm.Deterministic("total_output", extended["Y"].sum("sector"))
        cm.Deterministic("productivity", extended["Y"] / extended["L"])
        path = cm.compute_deterministics(result["path"], extend_tree=True)

    Y = result["path"]["variables"]["Y"]
    L = result["path"]["parameters"]["L"]
    xr_testing.assert_allclose(path["deterministics"]["total_output"], Y.sum("sector"))
    xr_testing.assert_allclose(path["deterministics"]["productivity"], Y / L)
    xr_testing.assert_identical(path["variables"], result["path"]["variables"])
    xr_testing.assert_identical(path["converged"], result["path"]["converged"])
    assert "deterministics" not in result["path"].children
    assert model.deterministic_names == []


def test_deterministics_of_a_single_state_have_no_step_dim():
    with CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
        Y = cm.Variable("Y", dims="sector")
        L = cm.Parameter("L", dims="sector")
        A = cm.Parameter("A", dims="sector")
        cm.Equation("Production", Y, A * L)
        cm.Deterministic("total_output", Y.sum("sector"))
        cm.Deterministic("productivity", Y / L)

    state = model.calibrate({"Y": np.array([100.0, 200.0]), "L": np.array([50.0, 40.0])})
    deterministics = cm.compute_deterministics(state, var_names="productivity", model=model)

    assert list(deterministics.data_vars) == ["productivity"]
    assert deterministics["productivity"].dims == ("sector",)
    np.testing.assert_allclose(deterministics["productivity"], [2.0, 5.0])


def test_deterministic_dims_follow_the_model_coords_order():
    with CGEModel(coords={"i": ["a", "b"], "j": ["x", "y", "z"]}) as model:
        P = cm.Variable("P", dims=("j", "i"))
        Q = cm.Parameter("Q", dims=("j", "i"))
        cm.Equation("prices", P, Q)
        deterministic = cm.Deterministic("P_squared", P**2)

    state = model.calibrate({"Q": np.arange(6.0).reshape(3, 2)})
    P_squared = cm.compute_deterministics(state, model=model)["P_squared"]

    assert deterministic.type.dims == ("i", "j")
    assert model["P_squared"] is deterministic
    assert model.deterministics[0].dims == ("i", "j")
    xr_testing.assert_allclose(P_squared, (state["variables"]["P"] ** 2).transpose("i", "j"))


def test_copy_carries_deterministics():
    with CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
        Y = cm.Variable("Y", dims="sector")
        L = cm.Parameter("L", dims="sector")
        A = cm.Parameter("A", dims="sector")
        cm.Equation("Production", Y, A * L)
        cm.Deterministic("total_output", Y.sum("sector"), description="Total output")

    clone = model.copy()
    state = model.calibrate({"Y": np.array([100.0, 200.0]), "L": np.array([50.0, 40.0])})

    assert clone["total_output"] is not model["total_output"]
    assert clone.deterministics[0].description == "Total output"
    np.testing.assert_allclose(cm.compute_deterministics(state, model=clone)["total_output"], 300.0)


@pytest.mark.parametrize(
    "register, message",
    [
        (
            lambda P: cm.Deterministic("P", P * 2),
            "already has a variable, parameter, data or deterministic",
        ),
        (
            lambda P: cm.Deterministic("constant", as_xtensor(1.0)),
            "uses no variables, parameters or data",
        ),
        (
            lambda P: cm.Deterministic("renamed", P.rename(i="k")),
            r"dims \['k'\] that are not in the model",
        ),
    ],
    ids=["duplicate_name", "no_model_objects", "unknown_dim"],
)
def test_invalid_deterministic_raises(register, message):
    with pytest.raises(ValueError, match=message):
        with CGEModel(coords={"i": ["a", "b"]}):
            P = cm.Variable("P", dims="i")
            register(P)


def test_deterministic_built_with_double_equals_raises():
    with pytest.raises(TypeError, match="deterministic 'excess' is a bool"):
        with CGEModel(coords={"i": ["a", "b"]}):
            P = cm.Variable("P", dims="i")
            Q = cm.Variable("Q", dims="i")
            cm.Deterministic("excess", P * 2 == Q)


@pytest.mark.parametrize(
    "tree, var_names, message",
    [
        (lambda state: state, "missing", r"\['missing'\] are not deterministics of the model"),
        (
            lambda state: xr.DataTree.from_dict(
                {
                    "variables": state["variables"].to_dataset(),
                    "parameters": state["parameters"].to_dataset().drop_vars("A"),
                }
            ),
            None,
            r"no values for \['A'\]",
        ),
    ],
    ids=["unknown_name", "missing_values"],
)
def test_invalid_compute_deterministics_raises(tree, var_names, message):
    with CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
        Y = cm.Variable("Y", dims="sector")
        L = cm.Parameter("L", dims="sector")
        A = cm.Parameter("A", dims="sector")
        cm.Equation("Production", Y, A * L)
        cm.Deterministic("total_output", Y.sum("sector"))
    state = model.calibrate({"Y": np.array([100.0, 200.0]), "L": np.array([50.0, 40.0])})

    with pytest.raises(ValueError, match=message):
        cm.compute_deterministics(tree(state), var_names=var_names, model=model)


def test_compute_deterministics_needs_a_deterministic():
    with CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
        Y = cm.Variable("Y", dims="sector")
        L = cm.Parameter("L", dims="sector")
        A = cm.Parameter("A", dims="sector")
        cm.Equation("Production", Y, A * L)
    state = model.calibrate({"Y": np.array([100.0, 200.0]), "L": np.array([50.0, 40.0])})

    with pytest.raises(ValueError, match="The model has no deterministics"):
        cm.compute_deterministics(state, model=model)


def absent_price_model():
    purchases = pd.DataFrame(
        [[3.0], [0.0]],
        index=pd.Index(["a", "b"], name="i"),
        columns=pd.Index(["household"], name="buyer"),
    )
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        x = cm.Variable("x", dims="i")
        p = cm.Variable("p", dims="i")
        c = cm.Parameter("c", dims="i")
        active = SymbolicSAM("sam", data=purchases).sel(buyer="household").ne(0.0)
        cm.Equation("Supply of <dim:i>", x, c)
        cm.Equation("Price of <dim:i>", pxm.where(active, p * x, 1.0), 1.0)
    return model


@pytest.mark.parametrize(
    "solver",
    [
        {"use_path_approximation": False},
        {"use_path_approximation": False, "optimizer_mode": "minimize"},
        {"use_optimizer": False, "n_path_steps": 20},
    ],
    ids=["root", "minimize", "path"],
)
def test_a_simulation_pins_a_price_that_no_equation_determines(solver):
    model = absent_price_model()
    state = {"x": np.array([2.0, 3.0]), "p": np.array([0.5, 7.0]), "c": np.array([2.0, 3.0])}

    result = model.simulate(
        state, final_values={"c": np.array([4.0, 3.0])}, progressbar=False, verbose=False, **solver
    )
    final = result["path" if solver.get("use_optimizer") is False else "optimizer"]["variables"]

    np.testing.assert_allclose(final["x"].isel(step=-1), [4.0, 3.0])
    np.testing.assert_allclose(final["p"].isel(step=-1), [0.25, 7.0], rtol=1e-6)


def test_a_model_with_replaced_data_simulates_with_its_own_pins():
    model = cm.replace_data(absent_price_model(), {"sam": np.array([[3.0], [2.0]])})

    result = model.simulate(
        {"x": np.array([2.0, 3.0]), "p": np.array([0.5, 1 / 3]), "c": np.array([2.0, 3.0])},
        final_values={"c": np.array([4.0, 5.0])},
        use_path_approximation=False,
        progressbar=False,
        verbose=False,
    )

    np.testing.assert_allclose(result["optimizer"]["variables"]["p"].isel(step=-1), [0.25, 0.2])


def test_compiling_a_model_with_pins_again_hits_the_compile_cache():
    model = absent_price_model().compile(functions_to_compile=["root"])
    misses = compile_cache_info().misses

    model.compile(functions_to_compile=["root"])

    assert compile_cache_info().misses == misses


def test_a_simulation_pins_a_price_between_checkpoints():
    model = absent_price_model()
    state = {"x": np.array([2.0, 3.0]), "p": np.array([0.5, 7.0]), "c": np.array([2.0, 3.0])}

    result = model.simulate(
        state,
        final_values={"c": np.array([4.0, 3.0])},
        n_path_steps=20,
        solve_every=5,
        use_optimizer=False,
        progressbar=False,
        verbose=False,
    )

    np.testing.assert_allclose(result["path"]["variables"]["p"].isel(step=-1), [0.25, 7.0])


@pytest.mark.parametrize(
    "solver",
    [{"use_path_approximation": False}, {"use_optimizer": False, "n_path_steps": 20}],
    ids=["root", "path"],
)
@pytest.mark.parametrize(
    "sparse_solver",
    [SuperLU(), UMFPACK(), UMFPACK(ordering="metis")],
    ids=["superlu", "umfpack", "umfpack_metis"],
)
def test_a_sparse_simulation_pins_a_price_its_replaced_equation_does_not_contain(
    solver, sparse_solver
):
    if isinstance(sparse_solver, UMFPACK):
        pytest.importorskip("scikits.umfpack")
    purchases = pd.DataFrame(
        [[3.0], [0.0]],
        index=pd.Index(["a", "b"], name="i"),
        columns=pd.Index(["household"], name="buyer"),
    )
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        x = cm.Variable("x", dims="i")
        p = cm.Variable("p", dims="i")
        c = cm.Parameter("c", dims="i")
        active = SymbolicSAM("sam", data=purchases).sel(buyer="household").ne(0.0)
        cm.Equation("Supply of <dim:i>", x, c)
        cm.Equation("Budget", pxm.where(active, p * x, 0.0).sum("i"), 1.0)
        cm.Equation("Total", x.sum("i"), c.sum("i"))
    model.compile(
        functions_to_compile=["root", "path"],
        use_sparse_matrices=True,
        sparse_solver=sparse_solver,
    )
    state = {"x": np.array([2.0, 3.0]), "p": np.array([0.5, 7.0]), "c": np.array([2.0, 3.0])}

    result = model.simulate(
        state, final_values={"c": np.array([4.0, 3.0])}, progressbar=False, verbose=False, **solver
    )
    final = result["path" if solver.get("use_optimizer") is False else "optimizer"]["variables"]

    np.testing.assert_allclose(final["p"].isel(step=-1), [0.25, 7.0], rtol=1e-6)


def test_a_calibrated_state_with_a_free_price_simulates_along_the_path():
    model = absent_price_model()
    state = model.calibrate({"c": np.array([2.0, 3.0]), "p": np.array([0.5, 7.0])})

    result = model.simulate(
        state,
        final_values={"c": np.array([4.0, 3.0])},
        use_optimizer=False,
        n_path_steps=20,
        progressbar=False,
        verbose=False,
    )

    np.testing.assert_allclose(result["path"]["variables"]["p"].isel(step=-1), [0.25, 7.0])


def test_a_simulation_rejects_an_initial_state_where_a_replaced_equation_does_not_hold():
    purchases = pd.DataFrame(
        [[3.0], [0.0]],
        index=pd.Index(["a", "b"], name="i"),
        columns=pd.Index(["household"], name="buyer"),
    )
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        x = cm.Variable("x", dims="i")
        p = cm.Variable("p", dims="i")
        c = cm.Parameter("c", dims="i")
        active = SymbolicSAM("sam", data=purchases).sel(buyer="household").ne(0.0)
        cm.Equation("Supply of <dim:i>", x, c)
        cm.Equation("Price of <dim:i>", pxm.where(active, p * x, x), 1.0)
    state = {"x": np.array([2.0, 3.0]), "p": np.array([0.5, 7.0]), "c": np.array([2.0, 3.0])}

    with pytest.raises(ValueError, match="'Price of b' does not hold at this point"):
        model.simulate(state, final_values={"c": np.array([4.0, 3.0])}, progressbar=False)


def test_the_compiled_system_holds_a_pin_in_place_of_the_replaced_equation():
    model = absent_price_model().compile(functions_to_compile=["root"], use_sparse_matrices=False)
    x, theta = variable_dict_to_flat_array(
        {"x": np.array([2.0, 3.0]), "p": np.array([0.5, 99.0]), "c": np.array([2.0, 3.0])},
        model.variables,
        model.parameters,
    )

    np.testing.assert_allclose(model.f_system(x, theta), [0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(np.asarray(model.f_jac(x, theta))[3], [0.0, 0.0, 0.0, 1.0])


def test_a_reverse_compressed_sparse_jacobian_holds_the_pin_in_place_of_its_own_equation():
    goods = ["a", "b", "c", "d", "e"]
    purchases = pd.DataFrame(
        [[5.0], [4.0], [3.0], [2.0], [0.0]],
        index=pd.Index(goods, name="i"),
        columns=pd.Index(["household"], name="buyer"),
    )
    with CGEModel(coords={"i": goods}) as model:
        x = cm.Variable("x", dims="i")
        p = cm.Variable("p", dims="i")
        c = cm.Parameter("c", dims="i")
        active = SymbolicSAM("sam", data=purchases).sel(buyer="household").ne(0.0)
        cm.Equation("Supply of <dim:i>", x, c)
        cm.Equation("Price of <dim:i>", pxm.where(active, p * x, 1.0), 1.0)
        cm.Equation("Total", cm.Variable("total"), x.sum("i"))
    sparse = model.copy().compile(functions_to_compile=["root"], use_sparse_matrices=True)
    dense = model.compile(functions_to_compile=["root"], use_sparse_matrices=False)
    point = np.random.default_rng(0).uniform(0.5, 1.5, size=(2, 11))
    x_values, theta = point[0], point[1, :5]

    _, jacobian = sparse.f_sparse_system_and_jac(x_values, theta)
    _, unpinned_jacobian = sparse.f_unpinned_system_and_jac(x_values, theta)

    np.testing.assert_allclose(jacobian.toarray(), np.asarray(dense.f_jac(x_values, theta)))
    np.testing.assert_array_equal(jacobian.toarray()[9], np.eye(11)[9])
    np.testing.assert_array_equal(unpinned_jacobian.toarray()[9], np.zeros(11))


def test_a_simulation_warns_when_the_shock_breaks_a_replaced_equation():
    purchases = pd.DataFrame(
        [[3.0], [0.0]],
        index=pd.Index(["a", "b"], name="i"),
        columns=pd.Index(["household"], name="buyer"),
    )
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        x = cm.Variable("x", dims="i")
        p = cm.Variable("p", dims="i")
        c = cm.Parameter("c", dims="i")
        k = cm.Parameter("k", dims="i")
        active = SymbolicSAM("sam", data=purchases).sel(buyer="household").ne(0.0)
        cm.Equation("Supply of <dim:i>", x, c)
        cm.Equation("Price of <dim:i>", pxm.where(active, p * x, k), 1.0)
    state = {
        "x": np.array([2.0, 3.0]),
        "p": np.array([0.5, 7.0]),
        "c": np.array([2.0, 3.0]),
        "k": np.array([1.0, 1.0]),
    }

    with pytest.warns(UserWarning, match="'Price of b' does not hold at the solution"):
        model.simulate(
            state,
            final_values={"k": np.array([1.0, 2.0])},
            use_path_approximation=False,
            progressbar=False,
            verbose=False,
        )


def test_a_model_whose_data_free_no_unknown_compiles_no_pins():
    with CGEModel() as plain:
        y = cm.Variable("y")
        a = cm.Parameter("a")
        cm.Equation("Scale", y, 2 * a)
    all_present = cm.replace_data(absent_price_model(), {"sam": np.array([[3.0], [2.0]])})

    for model in [all_present, plain]:
        model.compile(functions_to_compile=["root"])
        assert model._equation_pins is None


def sam_scaled_model():
    prior = pd.DataFrame([[0.0, 2.0], [3.0, 0.0]], index=["a", "b"], columns=["a", "b"])
    with CGEModel(coords={"sector": ["a", "b"]}) as model:
        Y = cm.Variable("Y", dims="sector")
        A = cm.Parameter("A", dims="sector")
        sam = SymbolicSAM("sam", data=prior)
        SymbolicSAM("other", data=prior)
        cm.Equation("Production", Y, A * sam.sum("col").rename(row="sector"))
    return model


def test_replace_data_changes_the_system_of_the_copy_only():
    model = sam_scaled_model()
    replaced = cm.replace_data(model, {"sam": np.array([[0.0, 4.0], [3.0, 0.0]])})
    x, theta = variable_dict_to_flat_array(
        {"Y": np.array([2.0, 3.0]), "A": np.array([1.0, 1.0])}, model.variables, model.parameters
    )

    for compiled, residual in [(model, [0.0, 0.0]), (replaced, [-2.0, 0.0])]:
        f_system = compiled.compile(functions_to_compile=["root"]).f_system
        np.testing.assert_allclose(f_system(x, theta), residual)


@pytest.mark.parametrize("shock", ["final_values", "final_delta", "final_delta_pct"])
def test_a_simulation_cannot_shock_data(shock, tmp_path):
    model = sam_scaled_model()
    state = {"Y": np.array([2.0, 3.0]), "A": np.array([1.0, 1.0])}
    (tmp_path / "saved.pkl").write_bytes(pickle.dumps({"saved": True}))

    with pytest.raises(ValueError, match="'sam' is data, which a simulation cannot shock"):
        model.simulate(
            state,
            **{shock: {"sam": np.ones((2, 2))}},
            simulation_name="saved",
            output_path=str(tmp_path),
            progressbar=False,
        )
    assert model.f_system is None


def test_replace_data_leaves_the_model_and_other_data_unchanged():
    model = sam_scaled_model()
    prior = model.get("sam").data

    replaced = cm.replace_data(model, {"sam": np.zeros((2, 2))})

    np.testing.assert_allclose(model.get("sam").data, prior)
    np.testing.assert_allclose(replaced.get("sam").data, np.zeros((2, 2)))
    np.testing.assert_allclose(replaced.get("other").data, prior)
    assert tuple(replaced.get_shape("sam")) == (2, 2)


def test_replace_data_aligns_labeled_values_with_the_model_coords():
    reordered = pd.DataFrame([[0.0, 3.0], [4.0, 0.0]], index=["b", "a"], columns=["b", "a"])

    labeled = xr.DataArray(
        reordered.to_numpy().T, dims=("col", "row"), coords={"col": ["b", "a"], "row": ["b", "a"]}
    )
    unlabeled = xr.DataArray(np.array([[0.0, 4.0], [3.0, 0.0]]), dims=("col", "row"))

    from_frame = cm.replace_data(sam_scaled_model(), {"sam": reordered})
    from_labeled_array = cm.replace_data(sam_scaled_model(), {"sam": labeled})
    from_unlabeled_array = cm.replace_data(sam_scaled_model(), {"sam": unlabeled})

    np.testing.assert_allclose(from_frame.get("sam").data, [[0.0, 4.0], [3.0, 0.0]])
    np.testing.assert_allclose(from_labeled_array.get("sam").data, [[0.0, 4.0], [3.0, 0.0]])
    np.testing.assert_allclose(from_unlabeled_array.get("sam").data, [[0.0, 3.0], [4.0, 0.0]])


def test_replace_data_takes_integer_values_as_the_float_data_the_model_was_built_with():
    model = sam_scaled_model()
    replaced = cm.replace_data(model, {"sam": np.array([[0, 4], [3, 0]])})
    x, theta = variable_dict_to_flat_array(
        {"Y": np.array([2.0, 3.0]), "A": np.array([1.0, 1.0])}, model.variables, model.parameters
    )

    assert replaced.get("sam").data.dtype == np.float64
    np.testing.assert_allclose(
        replaced.compile(functions_to_compile=["root"]).f_system(x, theta), [-2.0, 0.0]
    )


def test_an_equation_on_another_models_data_is_rejected():
    model = sam_scaled_model()
    replaced = cm.replace_data(model, {"sam": np.ones((2, 2))})

    with (
        replaced,
        pytest.raises(ValueError, match="uses inputs that are not objects of this model"),
    ):
        cm.Equation("Old income", cm.Variable("z"), model["sam"].sum())


@pytest.mark.parametrize(
    "data, message",
    [
        ({"tau": np.zeros((2, 2))}, "'tau' is not data of the model"),
        ({"sam": np.zeros((2, 2), dtype=complex)}, "Data 'sam' holds float64 values"),
        (
            {"sam": pd.DataFrame(np.zeros((2, 2)), index=["a", "c"], columns=["a", "b"])},
            "label 'row' differently from the model's coords",
        ),
        ({"sam": np.zeros((3, 2))}, r"Data 'sam' has shape \(3, 2\)"),
        (
            {"sam": xr.DataArray(np.zeros((3, 2)), dims=("row", "col"))},
            "have 3 entries along 'row'",
        ),
        ({"sam": pd.Series([1.0, 2.0], index=["a", "b"])}, "a Series with 1 axes"),
    ],
    ids=[
        "unknown_name",
        "lossy_dtype",
        "unknown_labels",
        "wrong_shape",
        "unlabeled_wrong_length",
        "too_few_labeled_axes",
    ],
)
def test_replace_data_rejects_values_it_cannot_place(data, message):
    with pytest.raises(ValueError, match=message):
        cm.replace_data(sam_scaled_model(), data)


def multiindex_income_model():
    accounts = pd.MultiIndex.from_tuples(
        [("Factor", "Capital"), ("Factor", "Labor"), ("Activity", "Agr")],
        names=["group", "account"],
    )
    coords = {"account": accounts}
    with CGEModel(coords=coords) as model:
        Y = cm.Variable("Y", dims="account")
        A = cm.Parameter("A", dims="account")
        cm.Equation("Income of <dim:account>", Y, 2.0 * A)
    return model, coords


def test_multiindex_coords_name_and_locate_labels_by_group():
    model, coords = multiindex_income_model()

    assert list(model.coords["account"].names) == ["account_group", "account_account"]
    assert list(coords["account"].names) == ["group", "account"]
    assert model.label_positions("account", "Factor") == [0, 1]
    assert model.label_positions("account", ("Activity", "Agr")) == 2
    assert model.unpacked_equation_names == [
        "Income of Factor/Capital",
        "Income of Factor/Labor",
        "Income of Activity/Agr",
    ]
    assert model.copy().label_positions("account", "Factor") == [0, 1]


def test_multiindex_coords_reach_simulation_results():
    model, _ = multiindex_income_model()
    state = model.calibrate({"A": np.array([1.0, 2.0, 3.0])})

    result = model.simulate(state, final_delta_pct={"A": 1.1}, progressbar=False)

    path = result["path"]["variables"]
    assert {"account_group", "account_account"} <= set(path.coords)
    np.testing.assert_allclose(
        result["optimizer"]["variables"]["Y"].sel(account="Factor").isel(step=-1), [2.2, 4.4]
    )


def test_models_with_different_data_reuse_compiled_functions():
    clear_compile_cache()
    sam_scaled_model().compile(functions_to_compile=["root"])
    cold = compile_cache_info()
    cm.replace_data(sam_scaled_model(), {"sam": np.ones((2, 2))}).compile(
        functions_to_compile=["root"]
    )
    replaced = compile_cache_info()

    assert replaced.misses == cold.misses
    assert replaced.hits > cold.hits


def test_a_copy_keeps_a_mask_its_equations_share():
    purchases = pd.DataFrame(
        [[3.0], [2.0]],
        index=pd.Index(["a", "b"], name="i"),
        columns=pd.Index(["household"], name="buyer"),
    )
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        x = cm.Variable("x", dims="i")
        p = cm.Variable("p", dims="i")
        c = cm.Parameter("c", dims="i")
        active = SymbolicSAM("sam", data=purchases).sel(buyer="household").ne(0.0)
        cm.Equation("Supply of <dim:i>", pxm.where(active, x, 0.0), pxm.where(active, c, 0.0))
        cm.Equation("Price of <dim:i>", pxm.where(active, p * x, 1.0), 1.0)

    def n_nodes(model):
        system, _, _ = xtensor_cge_primitives_to_pytensor(model)
        return len(io_toposort(list(graph_inputs([system])), [system]))

    assert n_nodes(model.copy()) == n_nodes(model)


def test_a_copy_keeps_a_mask_its_equations_share_and_reuses_compiled_functions():
    purchases = pd.DataFrame(
        [[3.0], [2.0]],
        index=pd.Index(["a", "b"], name="i"),
        columns=pd.Index(["household"], name="buyer"),
    )
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        x = cm.Variable("x", dims="i")
        p = cm.Variable("p", dims="i")
        c = cm.Parameter("c", dims="i")
        active = SymbolicSAM("sam", data=purchases).sel(buyer="household").ne(0.0)
        cm.Equation("Supply of <dim:i>", pxm.where(active, x, 0.0), pxm.where(active, c, 0.0))
        cm.Equation("Price of <dim:i>", pxm.where(active, p * x, 1.0), 1.0)
    clear_compile_cache()
    model.compile(functions_to_compile=["root"])
    cold = compile_cache_info()

    model.copy().compile(functions_to_compile=["root"])

    assert compile_cache_info().misses == cold.misses


def test_models_whose_data_free_an_unknown_reuse_compiled_functions():
    clear_compile_cache()
    absent_price_model().compile(functions_to_compile=["root"])
    cold = compile_cache_info()
    absent_price_model().compile(functions_to_compile=["root"])

    assert compile_cache_info().misses == cold.misses


def test_multiindex_level_names_are_prefixed_and_reserved():
    accounts = pd.MultiIndex.from_tuples([("Factor", "Labor"), ("Activity", "Agr")], names=[0, 1])

    with CGEModel(coords={"account": accounts}) as model:
        with pytest.raises(ValueError, match="conflicts with a level of an existing dimension"):
            cm.Variable("account_0", dims="account")

    assert list(model.coords["account"].names) == ["account_0", "account_1"]


def test_a_group_selects_on_a_model_variable_inside_an_equation():
    model, _ = multiindex_income_model()
    with model:
        factor_income = cm.Variable("factor_income")
        activity_income = cm.Variable("activity_income")
        cm.Equation("Factor income", factor_income, model["Y"].sel(account="Factor").sum("account"))
        cm.Equation("Activity income", activity_income, model["Y"].sel(account="Activity"))

    state = model.calibrate({"A": np.array([1.0, 2.0, 5.0])})

    np.testing.assert_allclose(state["variables"]["factor_income"], 6.0)
    np.testing.assert_allclose(state["variables"]["activity_income"], 10.0)
