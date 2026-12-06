from collections.abc import Sequence
from typing import Any

import xarray as xr

from pytensor.xtensor.type import XTensorVariable

from cge_modeling.base.cge import CGEModel
from cge_modeling.base.context import ModelObjectVariable, XTensorEquation, modelcontext


def Variable(
    name: str,
    dims: str | list[str] | tuple[str, ...] | None = None,
    *,
    description: str | None = None,
    latex_name: str | None = None,
    extend_subscript: bool | int = False,
    model: CGEModel | None = None,
) -> ModelObjectVariable:
    r"""
    Create an endogenous variable, which a solver finds the value of, and register it on a model.

    Parameters
    ----------
    name : str
        Name of the variable, unique among the model's variables and parameters.
    dims : str or sequence of str, optional
        Dimensions the variable is indexed by, each a key of the model's coords. Default is None, which makes a scalar.
    description : str, optional
        Description shown in :meth:`~cge_modeling.base.cge.CGEModel.summary`. Default is None.
    latex_name : str, optional
        LaTeX symbol used in tables, such as ``"alpha"``, which renders as :math:`\alpha`. Default is None, which uses
        ``name``.
    extend_subscript : bool or int, optional
        Move the last underscore-separated tokens of the name into the index subscript, so that ``"P_VA"`` indexed by
        ``i`` renders as :math:`P_{\mathrm{VA}, i}`. True moves one token, and an int moves that many. Default is
        False.
    model : CGEModel, optional
        Model to register the variable on. Default is None, which uses the model of the enclosing ``with`` block.

    Returns
    -------
    variable : XTensorVariable
        The variable as a symbolic xtensor, to build equations from.

    Examples
    --------
    Declare output indexed by sector, with a description for the model summary:

    .. code-block:: python

        import cge_modeling as cm

        with cm.CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
            Y = cm.Variable("Y", dims="sector", description="Output of each sector")

        model.variable_names  # ['Y']
    """
    return modelcontext(model)._register_model_object(
        name=name,
        dims=dims,
        kind="variable",
        description=description,
        latex_name=latex_name,
        extend_subscript=extend_subscript,
    )


def Parameter(
    name: str,
    dims: str | list[str] | tuple[str, ...] | None = None,
    *,
    description: str | None = None,
    latex_name: str | None = None,
    extend_subscript: bool | int = False,
    model: CGEModel | None = None,
) -> ModelObjectVariable:
    r"""
    Create a parameter, which stays fixed while a solver runs, and register it on a model.

    Parameters
    ----------
    name : str
        Name of the parameter, unique among the model's variables and parameters.
    dims : str or sequence of str, optional
        Dimensions the parameter is indexed by, each a key of the model's coords. Default is None, which makes a scalar.
    description : str, optional
        Description shown in :meth:`~cge_modeling.base.cge.CGEModel.summary`. Default is None.
    latex_name : str, optional
        LaTeX symbol used in tables, such as ``"alpha"``, which renders as :math:`\alpha`. Default is None, which uses
        ``name``.
    extend_subscript : bool or int, optional
        Move the last underscore-separated tokens of the name into the index subscript, so that ``"P_VA"`` indexed by
        ``i`` renders as :math:`P_{\mathrm{VA}, i}`. True moves one token, and an int moves that many. Default is
        False.
    model : CGEModel, optional
        Model to register the parameter on. Default is None, which uses the model of the enclosing ``with`` block.

    Returns
    -------
    parameter : XTensorVariable
        The parameter as a symbolic xtensor, to build equations from.

    Examples
    --------
    Declare a capital share that renders as a Greek letter:

    .. code-block:: python

        import cge_modeling as cm

        with cm.CGEModel() as model:
            alpha = cm.Parameter("alpha", latex_name="alpha", description="Capital share of output")

        model.parameter_names  # ['alpha']
    """
    return modelcontext(model)._register_model_object(
        name=name,
        dims=dims,
        kind="parameter",
        description=description,
        latex_name=latex_name,
        extend_subscript=extend_subscript,
    )


def freeze_data(model: CGEModel, *, var_names: str | Sequence[str] | None = None) -> CGEModel:
    """
    Return an uncompiled copy of ``model`` in which data, such as the matrix of a SAM, are constants.

    The compiler folds constants, so expressions that only read data are computed once, and a mask that is the same
    everywhere drops the branch it excludes. A model with unfrozen data compiles its own functions, because its data
    can change, while frozen models with the same data reuse each other's compiled functions. The exception is frozen
    data that leave an unknown no equation determines, such as the price of an absent good: the model then compiles
    its own functions, which hold that unknown fixed during :meth:`~cge_modeling.base.cge.CGEModel.simulate`. Frozen
    data cannot be changed with ``set_value``, and data declared on the copy afterward are not frozen.

    Parameters
    ----------
    model : CGEModel
        The model whose data to freeze. It is left unchanged.
    var_names : str or sequence of str, optional
        Names of the data to freeze. Default is None, which freezes all of them.

    Returns
    -------
    frozen : CGEModel
        A copy of ``model`` with the named data as constants.

    Examples
    --------
    Freeze the matrix of a SAM declared in a model:

    .. code-block:: python

        import pandas as pd

        import cge_modeling as cm

        accounts = ["Labor", "Firms", "Households"]
        prior = pd.DataFrame([[0.0, 100.0, 0.0],
                              [0.0, 0.0, 120.0],
                              [90.0, 15.0, 0.0]],
                             index=accounts,
                             columns=accounts)

        with cm.CGEModel() as model:
            sam = cm.SymbolicSAM("sam", data=prior)
            wage_bill = cm.Variable("wage_bill")
            cm.Equation("Wage bill", wage_bill, sam.sel(row="Labor", col="Firms"))

        frozen = cm.freeze_data(model)
        frozen.get("sam")  # a constant, which has no set_value
    """
    if var_names is None:
        var_names = model.data_names
    elif isinstance(var_names, str):
        var_names = [var_names]
    return model._copy(frozen_data=var_names)


def Equation(name: str, lhs: Any, rhs: Any, *, model: CGEModel | None = None) -> XTensorEquation:
    """
    Register the equation ``lhs = rhs`` on a :class:`~cge_modeling.base.cge.CGEModel`.

    The solver drives the residual ``lhs - rhs`` to zero. An equation over indexed objects holds once for each label
    combination of its dims.

    Parameters
    ----------
    name : str
        Name of the equation, unique in the model.
    lhs : XTensorVariable or float
        Left-hand side, built from the model's variables and parameters.
    rhs : XTensorVariable or float
        Right-hand side, built from the model's variables and parameters.
    model : CGEModel, optional
        Model to register the equation on. Default is None, which uses the model of the enclosing ``with`` block.

    Returns
    -------
    equation : XTensorEquation
        The registered equation, holding ``lhs``, ``rhs`` and the residual.

    Examples
    --------
    Make each sector's output its labor productivity times its labor, which registers one equation per sector:

    .. code-block:: python

        import cge_modeling as cm

        with cm.CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
            Y = cm.Variable("Y", dims="sector")
            L = cm.Parameter("L", dims="sector")
            A = cm.Parameter("A", dims="sector")
            cm.Equation("Production", Y, A * L)

        model.unpacked_equation_names  # ['Production [sector=Agriculture]', 'Production [sector=Industry]']
    """
    return modelcontext(model)._register_model_equation(name=name, lhs=lhs, rhs=rhs)


def Deterministic(
    name: str,
    expression: Any,
    *,
    description: str | None = None,
    latex_name: str | None = None,
    extend_subscript: bool | int = False,
    model: CGEModel | None = None,
) -> XTensorVariable:
    r"""
    Register a named quantity computed from a model's variables and parameters, such as tax revenue or a real wage.

    A deterministic is not part of the system the solvers work on, so declaring one leaves compiling, calibrating
    and simulating unchanged. Evaluate it on a solved state afterward with :func:`compute_deterministics`.

    Parameters
    ----------
    name : str
        Name of the deterministic, unique among the model's variables, parameters and deterministics.
    expression : XTensorVariable
        The quantity, built from the model's variables and parameters. Its dims are the deterministic's dims.
    description : str, optional
        Description of the quantity. Default is None, which uses ``name``.
    latex_name : str, optional
        LaTeX symbol used in tables, such as ``"omega"``, which renders as :math:`\omega`. Default is None, which
        uses ``name``.
    extend_subscript : bool or int, optional
        Move the last underscore-separated tokens of the name into the index subscript, as for
        :func:`Variable`. Default is False.
    model : CGEModel, optional
        Model to register the deterministic on. Default is None, which uses the model of the enclosing ``with``
        block.

    Returns
    -------
    deterministic : XTensorVariable
        The expression, with its dims in the order of the model coords.

    Examples
    --------
    Declare the wage bill of each sector and of the whole economy:

    .. code-block:: python

        import cge_modeling as cm

        with cm.CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
            L = cm.Variable("L", dims="sector", description="Labor employed in each sector")
            w = cm.Parameter("w", description="Wage")
            L_bar = cm.Parameter("L_bar", dims="sector", description="Labor supply to each sector")
            cm.Equation("Labor market", L, L_bar)

            wage_bill = cm.Deterministic("wage_bill", w * L, description="Wage bill of each sector")
            cm.Deterministic("total_wage_bill", wage_bill.sum("sector"), description="Total wage bill")

        model.deterministic_names  # ['wage_bill', 'total_wage_bill']
    """
    return modelcontext(model)._register_deterministic(
        name=name,
        expression=expression,
        description=description,
        latex_name=latex_name,
        extend_subscript=extend_subscript,
    )


def compute_deterministics(
    tree: xr.DataTree,
    *,
    var_names: str | Sequence[str] | None = None,
    extend_tree: bool = False,
    mode: str | None = None,
    model: CGEModel | None = None,
) -> xr.Dataset | xr.DataTree:
    """
    Evaluate a model's deterministics at every state in a calibration or simulation result.

    Every state in ``tree`` is evaluated in one call of a single compiled function, vectorized over the dims of
    ``tree`` that are not model dims, such as ``step``. Those dims carry over to the result.

    Parameters
    ----------
    tree : xr.DataTree
        A tree with ``variables`` and ``parameters`` children that hold a value for every variable and parameter of
        the model, such as the result of :meth:`~cge_modeling.base.cge.CGEModel.calibrate`, or ``result["path"]``
        or ``result["optimizer"]`` of :meth:`~cge_modeling.base.cge.CGEModel.simulate`.
    var_names : str or sequence of str, optional
        Names of the deterministics to evaluate. Default is None, which evaluates all of them.
    extend_tree : bool, optional
        Return a copy of ``tree`` with the deterministics in a ``deterministics`` child, replacing any it already
        has. Default is False, which returns the deterministics alone.
    mode : str, optional
        PyTensor compile mode. Default is PyTensor's default mode.
    model : CGEModel, optional
        Model whose deterministics are evaluated. Default is None, which uses the model of the enclosing ``with``
        block.

    Returns
    -------
    deterministics : xr.Dataset or xr.DataTree
        One data variable per deterministic, or ``tree`` extended with them when ``extend_tree`` is True.

    Examples
    --------
    Add a deterministic to a copy of a model, then trace it along the path of a productivity shock:

    .. code-block:: python

        import numpy as np

        import cge_modeling as cm

        with cm.CGEModel(coords={"sector": ["Agriculture", "Industry"]}) as model:
            Y = cm.Variable("Y", dims="sector", description="Output of each sector")
            L = cm.Parameter("L", dims="sector", description="Labor employed in each sector")
            A = cm.Parameter("A", dims="sector", description="Labor productivity of each sector")
            cm.Equation("Production", Y, A * L)

        values = {"Y": np.array([100.0, 200.0]), "L": np.array([50.0, 40.0]), "A": np.array([2.0, 5.0])}
        result = model.simulate(initial_state=values,
                                final_delta_pct={"A": 1.1},
                                use_optimizer=False,
                                n_path_steps=10,
                                progressbar=False)

        with model.copy() as extended:
            cm.Deterministic("total_output", extended["Y"].sum("sector"), description="Total output")
            path = cm.compute_deterministics(result["path"], extend_tree=True)

        path["deterministics"]["total_output"]  # one value per step, from 300 to 330
    """
    return modelcontext(model)._compute_deterministics(
        tree=tree, var_names=var_names, extend_tree=extend_tree, mode=mode
    )
