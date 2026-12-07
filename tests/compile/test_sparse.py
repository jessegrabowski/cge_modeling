import ctypes
import sys

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
import scipy.sparse as sp

import cge_modeling as cm
import cge_modeling.solvers.sparse_root.direction as direction_module

from cge_modeling.base.utilities import variable_dict_to_flat_array
from cge_modeling.compile.sparse import (
    SparseJacobianLayout,
    color_jacobian_columns,
    color_jacobian_rows,
    compile_sparse_path_tangent,
    compile_sparse_system_and_jacobian,
    compressed_jacobian,
    sparse_linear_solver,
)
from cge_modeling.solvers.sparse_root import NewtonDirection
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


def test_coloring_never_shares_a_color_within_a_row_of_a_tridiagonal_pattern():
    n = 30
    pattern = np.eye(n, dtype=bool) | np.eye(n, k=1, dtype=bool) | np.eye(n, k=-1, dtype=bool)

    colors = color_jacobian_columns(pattern)

    for row in pattern:
        row_colors = colors[row]
        assert len(set(row_colors)) == len(row_colors)
    assert colors.max() + 1 == 3


def test_coloring_never_shares_a_color_within_a_row_of_a_pattern_with_one_dense_row():
    rng = np.random.default_rng(0)
    pattern = rng.uniform(size=(200, 200)) < 0.01
    pattern[0, :150] = True

    colors = color_jacobian_columns(pattern)

    for row in pattern:
        assert len(set(colors[row])) == row.sum()


def test_row_coloring_of_a_pattern_with_one_dense_row_never_shares_a_color_within_a_column():
    rng = np.random.default_rng(0)
    pattern = rng.uniform(size=(200, 200)) < 0.01
    pattern[0, :150] = True

    colors = color_jacobian_rows(pattern)

    for column in pattern.T:
        assert len(set(colors[column])) == column.sum()
    assert colors.max() + 1 < color_jacobian_columns(pattern).max() + 1


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_layout_assembles_the_jacobian_from_its_compressed_form(mode):
    rng = np.random.default_rng(0)
    pattern = rng.uniform(size=(12, 15)) < 0.2
    jacobian = np.where(pattern, rng.normal(size=pattern.shape), 0.0)
    colors = color_jacobian_columns(pattern) if mode == "forward" else color_jacobian_rows(pattern)
    seeds = (colors[None, :] == np.arange(colors.max() + 1)[:, None]).astype(float)
    compressed = seeds @ jacobian.T if mode == "forward" else seeds @ jacobian

    assembled = SparseJacobianLayout.from_pattern(pattern, colors, mode=mode).assemble(compressed)

    np.testing.assert_array_equal(assembled.toarray(), jacobian)


def residuals_with_one_dense_row(X, y, a, b):
    return pt.concatenate(
        [(X**2 * a).ravel() - 1, (y * b)[:4] - 2, (pt.prod(X) + (y * b).sum())[None]]
    )


@pytest.mark.parametrize("mode", ["forward", "reverse"])
def test_compressed_system_and_path_tangent_match_the_dense_ones_for_matrix_and_vector_variables(
    mode,
):
    X, a = pt.matrix("X", shape=(3, 4)), pt.matrix("a", shape=(3, 4))
    y, b = pt.vector("y", shape=(5,)), pt.vector("b", shape=(5,))
    system = residuals_with_one_dense_row(X, y, a, b)
    x_flat, theta_flat = pt.vector("x", shape=(17,)), pt.vector("theta", shape=(17,))
    dense_system = residuals_with_one_dense_row(
        x_flat[:12].reshape((3, 4)), x_flat[12:], theta_flat[:12].reshape((3, 4)), theta_flat[12:]
    )
    x, theta, theta_step = np.random.default_rng(0).uniform(0.5, 1.5, size=(3, 17))
    dense_jacobian, parameter_jacobian = pytensor.function(
        [x_flat, theta_flat], pt.jacobian(dense_system, [x_flat, theta_flat])
    )(x, theta)
    pattern = dense_jacobian != 0.0
    colors = color_jacobian_columns(pattern) if mode == "forward" else color_jacobian_rows(pattern)
    layout = SparseJacobianLayout.from_pattern(pattern, colors, mode=mode)

    compressed, seeds = compressed_jacobian(system, [X, y], mode=mode)
    bound_inputs = [(seeds, layout.seeds())]
    residual, jacobian = compile_sparse_system_and_jacobian(
        system, [X, y], [a, b], compressed=compressed, layout=layout, bound_inputs=bound_inputs
    )(x, theta)
    x_step = compile_sparse_path_tangent(
        system,
        [X, y],
        [a, b],
        compressed=compressed,
        layout=layout,
        bound_inputs=bound_inputs,
        linear_solver=sparse_linear_solver(cm.SuperLU()),
    )(x, theta, theta_step)

    np.testing.assert_allclose(
        residual, pytensor.function([x_flat, theta_flat], dense_system)(x, theta)
    )
    np.testing.assert_allclose(jacobian.toarray(), dense_jacobian, rtol=1e-12)
    np.testing.assert_allclose(
        x_step, -np.linalg.solve(dense_jacobian, parameter_jacobian @ theta_step)
    )


@pytest.mark.parametrize(
    "build, calibrated_values",
    [
        (build_model_1, lambda: calibrate_model_1(**model_1_data)),
        (build_model_2, lambda: calibrate_model_2(**model_2_data)),
        (build_model_3, lambda: calibrate_model_3(**model_3_data)),
        (
            lambda: build_model_4(closure="savings_driven"),
            lambda: calibrate_model_4(**model_4_data),
        ),
        (build_model_5, lambda: calibrate_model_5(**model_5_data)),
    ],
    ids=["model_1", "model_2", "model_3", "model_4", "model_5"],
)
def test_sparse_jacobian_matches_the_dense_jacobian(build, calibrated_values):
    dense = build().compile(functions_to_compile=["root"], use_sparse_matrices=False)
    sparse = build().compile(functions_to_compile=["root"], use_sparse_matrices=True)
    x, theta = variable_dict_to_flat_array(calibrated_values(), dense.variables, dense.parameters)
    x = x * np.random.default_rng(0).uniform(0.9, 1.1, size=x.shape)

    residual, jacobian = sparse.f_sparse_system_and_jac(x, theta)

    np.testing.assert_allclose(residual, dense.f_system(x, theta))
    np.testing.assert_allclose(jacobian.toarray(), dense.f_jac(x, theta), rtol=1e-10, atol=1e-10)
    assert jacobian.nnz < jacobian.shape[0] * jacobian.shape[1]


@pytest.mark.parametrize(
    "model_id, build, calibrated_values",
    [
        (1, build_model_1, lambda: calibrate_model_1(**model_1_data)),
        (2, build_model_2, lambda: calibrate_model_2(**model_2_data)),
    ],
    ids=["model_1", "model_2"],
)
def test_sparse_simulation_matches_the_dense_simulation(model_id, build, calibrated_values):
    dense = load_and_cache_model(model_id, use_sparse_matrices=False)
    sparse = build().compile(functions_to_compile=["root", "path"], use_sparse_matrices=True)
    initial_state = calibrated_values()
    shock = {"L_s": 0.1}

    dense_result = dense.simulate(
        initial_state, final_delta_pct=shock, n_path_steps=20, progressbar=False
    )
    sparse_result = sparse.simulate(
        initial_state, final_delta_pct=shock, n_path_steps=20, progressbar=False
    )

    assert sparse_result["optimizer_result"].converged
    for stage in ("path", "optimizer"):
        for name, values in dense_result[stage]["variables"].dataset.data_vars.items():
            np.testing.assert_allclose(
                sparse_result[stage]["variables"][name].values, values.values, rtol=1e-8, atol=1e-8
            )


def test_sparse_matrices_reject_the_scan_path():
    with pytest.raises(ValueError, match="use_scan_path=False"):
        build_model_1().compile(
            functions_to_compile=["path"],
            use_scan_path=True,
            use_sparse_matrices=True,
        )


@pytest.mark.parametrize(
    "options, error, message",
    [
        ({"use_sparse_matrices": True, "sparse_solver": "umfpack"}, TypeError, "cm.SuperLU"),
        ({"use_sparse_matrices": False, "sparse_solver": "umfpack"}, TypeError, "cm.SuperLU"),
        (
            {"use_sparse_matrices": False, "sparse_solver": cm.UMFPACK()},
            ValueError,
            "use_sparse_matrices=True",
        ),
        (
            {"use_sparse_matrices": False, "sparse_solver": cm.SuperLU(permc_spec="NATURAL")},
            ValueError,
            "use_sparse_matrices=True",
        ),
    ],
    ids=[
        "string_solver",
        "string_solver_with_dense_matrices",
        "umfpack_with_dense_matrices",
        "superlu_options_with_dense_matrices",
    ],
)
def test_compile_rejects_an_invalid_sparse_solver(options, error, message):
    with pytest.raises(error, match=message):
        build_model_1().compile(functions_to_compile=["root", "path"], **options)


def test_umfpack_without_scikit_umfpack_names_the_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "scikits.umfpack", None)

    with pytest.raises(ImportError, match="conda install -c conda-forge scikit-umfpack"):
        build_model_1().compile(
            functions_to_compile=["root", "path"],
            use_sparse_matrices=True,
            sparse_solver=cm.UMFPACK(),
        )


def test_umfpack_solve_of_a_singular_jacobian_falls_back_to_the_gradient():
    pytest.importorskip("scikits.umfpack")
    jac = sp.csc_matrix([[1.0, 2.0], [2.0, 4.0]])
    res = np.array([1.0, 2.0])

    proposal = NewtonDirection(linear_solver=sparse_linear_solver(cm.UMFPACK())).compute(
        np.zeros(2), res, jac
    )

    assert proposal.kind == "gradient_fallback"
    np.testing.assert_allclose(proposal.direction, -(jac.T @ res))


def test_umfpack_solve_matches_a_dense_solve():
    pytest.importorskip("scikits.umfpack")
    rng = np.random.default_rng(0)
    matrix = (
        sp.random(30, 30, density=0.1, random_state=rng, format="csc")
        + sp.eye(30, format="csc") * 5
    )
    rhs = rng.normal(size=30)

    solution = sparse_linear_solver(cm.UMFPACK())(matrix.tocsc(), rhs)

    np.testing.assert_allclose(solution, np.linalg.solve(matrix.toarray(), rhs))


def test_umfpack_analyzes_each_pattern_once_and_factorizes_every_linear_system(monkeypatch):
    umfpack = pytest.importorskip("scikits.umfpack")
    calls = {"symbolic": 0, "numeric": 0}

    def counting(name):
        method = getattr(umfpack.UmfpackContext, name)

        def count(self, matrix):
            calls[name] += 1
            return method(self, matrix)

        return count

    for name in calls:
        monkeypatch.setattr(umfpack.UmfpackContext, name, counting(name))
    model = build_model_1().compile(
        functions_to_compile=["root", "path"],
        step_method="rk4",
        use_sparse_matrices=True,
        sparse_solver=cm.UMFPACK(),
    )
    initial_state = calibrate_model_1(**model_1_data)

    root_result = model.simulate(
        initial_state, final_delta_pct={"L_s": 1.2}, use_path_approximation=False, progressbar=False
    )
    root_calls = dict(calls)
    model.simulate(
        initial_state,
        final_delta_pct={"L_s": 1.2},
        n_path_steps=10,
        use_optimizer=False,
        progressbar=False,
    )

    assert root_result["optimizer_result"].converged
    assert root_calls == {"symbolic": 1, "numeric": root_result["optimizer_result"].nit}
    assert calls == {"symbolic": 2, "numeric": root_calls["numeric"] + 4 * 10}


@pytest.mark.parametrize(
    "sparse_solver, ordering",
    [(cm.UMFPACK(), "AMD"), (cm.UMFPACK(ordering="metis"), "METIS")],
    ids=["default", "metis"],
)
def test_umfpack_options_choose_the_ordering_of_the_symbolic_analysis(sparse_solver, ordering):
    umfpack = pytest.importorskip("scikits.umfpack")
    matrix = sp.diags([1.0, 4.0, 1.0], offsets=[-1, 0, 1], shape=(50, 50), format="csc")
    rhs = np.arange(1.0, 51.0)
    solve = sparse_linear_solver(sparse_solver)

    np.testing.assert_allclose(solve(matrix, rhs), np.linalg.solve(matrix.toarray(), rhs))
    assert solve.context.info[umfpack.UMFPACK_ORDERING_USED] == getattr(
        umfpack, f"UMFPACK_ORDERING_{ordering}"
    )


@pytest.mark.parametrize("ordering", ["amd", "metis"])
def test_umfpack_solves_without_printing_reports(ordering, capfd):
    pytest.importorskip("scikits.umfpack")
    matrix = sp.diags([1.0, 4.0, 1.0], offsets=[-1, 0, 1], shape=(50, 50), format="csc")

    sparse_linear_solver(cm.UMFPACK(ordering=ordering))(matrix, np.ones(50))
    # CHOLMOD prints through C's own stdout buffer, which Python's flush does not reach.
    ctypes.CDLL(None).fflush(None)

    assert capfd.readouterr().out == ""


def test_superlu_options_choose_the_column_ordering(monkeypatch):
    orderings = []
    spsolve = direction_module.spsolve

    def recording_spsolve(matrix, rhs, **kwargs):
        orderings.append(kwargs["permc_spec"])
        return spsolve(matrix, rhs, **kwargs)

    monkeypatch.setattr(direction_module, "spsolve", recording_spsolve)
    matrix = sp.diags([1.0, 4.0, 1.0], offsets=[-1, 0, 1], shape=(5, 5), format="csc")
    rhs = np.arange(1.0, 6.0)

    solution = sparse_linear_solver(cm.SuperLU(permc_spec="NATURAL"))(matrix, rhs)

    np.testing.assert_allclose(solution, np.linalg.solve(matrix.toarray(), rhs))
    assert orderings == ["NATURAL"]


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda: cm.UMFPACK(ordering="colamd"), "Unknown UMFPACK ordering 'colamd'"),
        (lambda: cm.SuperLU(permc_spec="metis"), "Unknown SuperLU permc_spec 'metis'"),
    ],
    ids=["umfpack", "superlu"],
)
def test_solver_options_reject_an_unknown_ordering(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_umfpack_solver_analyzes_again_only_when_the_pattern_changes(monkeypatch):
    umfpack = pytest.importorskip("scikits.umfpack")
    symbolic = umfpack.UmfpackContext.symbolic
    analyzed = []

    def counting_symbolic(self, matrix):
        analyzed.append(matrix.nnz)
        return symbolic(self, matrix)

    monkeypatch.setattr(umfpack.UmfpackContext, "symbolic", counting_symbolic)
    solve = sparse_linear_solver(cm.UMFPACK())
    tridiagonal = sp.diags([1.0, 4.0, 1.0], offsets=[-1, 0, 1], shape=(5, 5), format="csc")
    rhs = np.arange(1.0, 6.0)

    for matrix in (tridiagonal, 2 * tridiagonal, sp.eye(5, format="csc") * 3, tridiagonal):
        np.testing.assert_allclose(solve(matrix, rhs), np.linalg.solve(matrix.toarray(), rhs))

    assert analyzed == [13, 5, 13]


@pytest.mark.parametrize("method", ["lm", "hybr"])
def test_sparse_root_rejects_any_scipy_method(method):
    model = build_model_1().compile(functions_to_compile=["root"], use_sparse_matrices=True)
    initial_state = calibrate_model_1(**model_1_data)

    with pytest.raises(ValueError, match="solver="):
        model.simulate(
            initial_state,
            final_delta_pct={"L_s": 0.1},
            use_path_approximation=False,
            method=method,
            progressbar=False,
        )


def test_sparse_root_takes_the_scipy_xtol_option_as_its_step_tolerance():
    model = build_model_1().compile(functions_to_compile=["root"], use_sparse_matrices=True)
    initial_state = calibrate_model_1(**model_1_data)

    with pytest.warns(UserWarning, match="Optimizer did not converge"):
        result = model.simulate(
            initial_state,
            final_delta_pct={"L_s": 0.5},
            use_path_approximation=False,
            options={"xtol": 1e3},
            progressbar=False,
            verbose=False,
        )

    assert result["optimizer_result"].nit == 1
    assert not result["optimizer_result"].converged


@pytest.mark.parametrize(
    "root_kwargs, message",
    [
        ({"options": {"maxfev": 2}}, "'maxfev' has no sparse_root equivalent"),
        ({"x_tol": 1e-12, "options": {"xtol": 1e3}}, "Pass x_tol alone"),
    ],
    ids=["no_equivalent", "xtol_alongside_x_tol"],
)
def test_sparse_root_rejects_scipy_options_it_cannot_honor(root_kwargs, message):
    model = build_model_1().compile(functions_to_compile=["root"], use_sparse_matrices=True)
    initial_state = calibrate_model_1(**model_1_data)

    with pytest.raises(ValueError, match=message):
        model.simulate(
            initial_state,
            final_delta_pct={"L_s": 0.1},
            use_path_approximation=False,
            progressbar=False,
            **root_kwargs,
        )
