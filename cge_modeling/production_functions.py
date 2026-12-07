from collections.abc import Sequence
from functools import reduce
from operator import add, mul
from typing import TYPE_CHECKING, cast

import numpy as np

from pytensor.graph.traversal import explicit_graph_inputs
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.math import where
from pytensor.xtensor.type import XTensorVariable

from cge_modeling.base.context import XTensorEquation, modelcontext
from cge_modeling.model import Equation

if TYPE_CHECKING:
    from cge_modeling.base.cge import CGEModel

EquationSpec = tuple[str, XTensorVariable, XTensorVariable]
FactorMask = bool | XTensorVariable


def _check_one_per_factor(
    factors: Sequence[XTensorVariable], *, noun: str, **per_factor: Sequence
) -> None:
    for label, values in per_factor.items():
        if len(values) != len(factors):
            raise ValueError(
                f"Expected one {label} per {noun}, found {_count(len(factors), noun)} and "
                f"{_count(len(values), label)}."
            )


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _check_factors_named(factors: Sequence[XTensorVariable]) -> None:
    unnamed = [position for position, factor in enumerate(factors) if factor.name is None]
    if unnamed:
        raise ValueError(
            f"Factors at positions {unnamed} have no name. Pass model objects, not expressions built from them."
        )


def _complete_factor_shares(
    factors: Sequence[XTensorVariable],
    factor_prices: Sequence[XTensorVariable],
    factor_shares: Sequence[XTensorVariable | float],
) -> list[XTensorVariable | float]:
    """
    Check that there is one price per factor, and return one share per factor.

    With one share fewer than factors, the last share is one minus the sum of the others.
    """
    _check_one_per_factor(factors, noun="factor", price=factor_prices)
    n_factors = len(factors)
    if len(factor_shares) == n_factors:
        return list(factor_shares)
    if len(factor_shares) == n_factors - 1:
        return [*factor_shares, 1 - reduce(add, factor_shares, 0.0)]
    raise ValueError(
        f"Expected {n_factors} factor shares, or {n_factors - 1} with the last implied, found {len(factor_shares)}."
    )


def _register_equations(
    model: "CGEModel", specs: Sequence[EquationSpec]
) -> tuple[XTensorEquation, ...]:
    """Register ``(name, lhs, rhs)`` specs on ``model`` after checking that every name is free."""
    names = [name for name, _, _ in specs]
    taken = [name for name in names if name in model.equation_names]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if taken or repeated:
        raise ValueError(
            f"Cannot register the block: equation names {taken + repeated} are already taken or repeated."
        )
    return tuple(Equation(name, lhs, rhs, model=model) for name, lhs, rhs in specs)


def _quantity_spec(
    name: str,
    relation: str,
    quantity: XTensorVariable,
    price: XTensorVariable,
    value: XTensorVariable,
) -> EquationSpec:
    """
    Write the equation for ``quantity`` in value form, ``price * quantity = value``, named
    ``"{name}: {relation} {quantity}"``.

    In value form each demand or supply enters Walras' law with a constant weight, so a path step, which holds
    every linearized residual at zero, also holds the Walrasian residual at zero when prices are variables.
    """
    return (f"{name}: {relation} {quantity.name}", price * quantity, value)


def _factor_masks(
    factors: Sequence[XTensorVariable], factor_mask: Sequence[FactorMask] | None, *, noun: str
) -> list[XTensorVariable | None]:
    """Return one boolean xtensor per factor, true where the factor is present, or None where it always is."""
    if factor_mask is None:
        return [None] * len(factors)
    _check_one_per_factor(factors, noun=noun, mask=factor_mask)
    return [_as_mask(factor, mask) for factor, mask in zip(factors, factor_mask, strict=True)]


def _as_mask(factor: XTensorVariable, mask: FactorMask) -> XTensorVariable | None:
    if isinstance(mask, bool | np.bool_):
        return None if mask else cast(XTensorVariable, as_xtensor(np.asarray(False)))
    if not isinstance(mask, XTensorVariable):
        raise TypeError(
            f"The mask of {factor.name} is a {type(mask).__name__}, not a bool or a boolean xtensor."
        )
    if list(explicit_graph_inputs([mask])):
        raise ValueError(
            f"The mask of {factor.name} depends on variables or parameters. Build masks from data, such as a "
            "selection of a SymbolicSAM, which no shock can change."
        )
    if mask.type.dtype != "bool":
        raise ValueError(f"The mask of {factor.name} has dtype {mask.type.dtype}, not bool.")
    extra_dims = [dim for dim in mask.type.dims if dim not in factor.type.dims]
    if extra_dims:
        raise ValueError(
            f"The mask of {factor.name} has dims {extra_dims}, which {factor.name} does not have."
        )
    return mask


def _output_present(
    output: XTensorVariable, output_mask: FactorMask | None
) -> XTensorVariable | None:
    """Return a boolean xtensor, true where the output is present, or None where it always is."""
    return None if output_mask is None else _as_mask(output, output_mask)


def _within_output(
    present: Sequence[XTensorVariable | None], output_present: XTensorVariable | None
) -> list[XTensorVariable | None]:
    """Mark every factor absent wherever the output is absent."""
    if output_present is None:
        return list(present)
    return [
        output_present if is_present is None else is_present & output_present
        for is_present in present
    ]


def _spec_where_present(
    name: str, lhs: XTensorVariable, rhs: XTensorVariable, is_present: XTensorVariable | None
) -> EquationSpec:
    """Write ``lhs = rhs``, which reads ``0 = 0`` where ``is_present`` is false."""
    return (name, _where_present(is_present, lhs, 0.0), _where_present(is_present, rhs, 0.0))


def _ces_quantity_specs(
    name: str,
    relation: str,
    output: XTensorVariable,
    output_price: XTensorVariable,
    quantities: Sequence[XTensorVariable],
    prices: Sequence[XTensorVariable],
    shares: Sequence[XTensorVariable | float],
    present: Sequence[XTensorVariable | None],
    tfp: XTensorVariable | float,
    epsilon: XTensorVariable | float,
) -> list[EquationSpec]:
    """Write one value-form CES quantity equation per share, with zero value where the quantity is not present."""
    specs = []
    for quantity, price, share, is_present in zip(quantities, prices, shares, present, strict=True):
        relative_price = _where_present(is_present, share * output_price * tfp / price, 1.0)
        value = price * output / tfp * relative_price**epsilon
        specs.append(
            _quantity_spec(
                name=name,
                relation=relation,
                quantity=quantity,
                price=price,
                value=_where_present(is_present, value, 0.0),
            )
        )
    return specs


def _cobb_douglas_term(
    factor: XTensorVariable, share: XTensorVariable | float, is_present: XTensorVariable | None
) -> XTensorVariable:
    """Return ``factor ** share``, which is one where the factor is not present."""
    return _where_present(is_present, factor, 1.0) ** share


def _where_present(
    is_present: XTensorVariable | None, value: XTensorVariable, fallback: float
) -> XTensorVariable:
    """Return ``value`` where ``is_present`` and ``fallback`` elsewhere, or ``value`` when there is no mask."""
    if is_present is None:
        return value
    return where(is_present, value, fallback)


def _check_without_factor_dim(factor_dim: str, **objects: XTensorVariable) -> None:
    for label, value in objects.items():
        if factor_dim in value.type.dims:
            raise ValueError(
                f"{label} has the factor dim {factor_dim!r}, which the block sums over."
            )


def CobbDouglas(
    name: str,
    *,
    output: XTensorVariable,
    output_price: XTensorVariable,
    factors: Sequence[XTensorVariable],
    factor_prices: Sequence[XTensorVariable],
    factor_shares: Sequence[XTensorVariable | float],
    tfp: XTensorVariable | float,
    factor_mask: Sequence[FactorMask] | None = None,
    output_mask: FactorMask | None = None,
    model: "CGEModel | None" = None,
) -> tuple[XTensorEquation, ...]:
    r"""
    Register a Cobb-Douglas production block on ``model``, or on the active :class:`~cge_modeling.base.cge.CGEModel`.

    The block is the technology and one cost-minimizing demand per factor:

    .. math::

        Y = A \prod_i X_i^{\alpha_i}, \qquad P_i X_i = \alpha_i P_Y Y

    Parameters
    ----------
    name : str
        Name of the production equation. Each demand equation is named ``"{name}: demand for {factor}"``.
    output, output_price : XTensorVariable
        The output :math:`Y` and its price :math:`P_Y`.
    factors, factor_prices : sequence of XTensorVariable
        The factors :math:`X_i`, which must be model objects, and their prices :math:`P_i`, in matching order.
    factor_shares : sequence of XTensorVariable or float
        The shares :math:`\alpha_i`, one per factor. With one share fewer than factors, the last share is one
        minus the sum of the others. A share of zero does not mark an absent factor. Declare absent factors with
        ``factor_mask``.
    tfp : XTensorVariable or float
        Total factor productivity :math:`A`.
    factor_mask : sequence of bool or XTensorVariable, optional
        Whether each factor is present, one entry per factor, as a bool or a boolean mask over the factor's dims built
        from data, such as ``sam.sel(...).ne(0)``. An absent factor has zero demand and drops out of the technology.
        Calibration cannot determine its share, so give it in the calibration data, with NaN for the shares to solve
        for. Default is None, which marks every factor present.
    output_mask : bool or XTensorVariable, optional
        Whether the output is present, as a bool or a boolean mask over the output's dims built from data, such as
        ``sam.sel(...).ne(0)``. Where the output is absent, the production equation reads ``0 = 0`` and every factor is
        absent, so no equation of the block determines the output price. When the mask comes from data, a
        simulation holds that price at its value in the initial state. Masks on the factors do not remove the production
        equation, so where every factor is absent, mark the output absent too. Default is None, which marks the output
        present everywhere.
    model : CGEModel, optional
        Model to register the equations on. Default is None, which uses the model of the enclosing ``with`` block.

    Returns
    -------
    equations : tuple of XTensorEquation
        The production equation, then one demand equation per factor, in factor order.

    Examples
    --------
    Register a two-factor Cobb-Douglas technology, which adds the production equation and one demand per factor:

    .. code-block:: python

        import cge_modeling as cm

        from cge_modeling.production_functions import CobbDouglas

        with cm.CGEModel() as model:
            Y = cm.Variable("Y", description="Output")
            P = cm.Variable("P", description="Output price")
            K = cm.Variable("K", description="Capital demand")
            L = cm.Variable("L", description="Labor demand")
            r = cm.Parameter("r", description="Rental rate of capital")
            w = cm.Parameter("w", description="Wage")
            alpha = cm.Parameter("alpha", description="Capital share")
            A = cm.Parameter("A", description="Total factor productivity")

            CobbDouglas("Production",
                        output=Y,
                        output_price=P,
                        factors=[K, L],
                        factor_prices=[r, w],
                        factor_shares=[alpha],
                        tfp=A)

        print(model.equation_names)
        # ['Production', 'Production: demand for K', 'Production: demand for L']

    Mask what a SAM shows as empty. Services pay no capital, so ``factor_mask`` keeps their capital demand at zero
    and drops capital from their technology. The nuclear sector has no activity, so ``output_mask`` drops its
    production equation. Both masks read the SAM, so they follow its values through :func:`~cge_modeling.replace_data`:

    .. code-block:: python

        import pandas as pd

        import cge_modeling as cm

        from cge_modeling.production_functions import CobbDouglas

        sectors = ["Agr", "Ser", "Nuc"]
        payments = pd.DataFrame([[4.0, 0.0, 0.0],
                                 [6.0, 3.0, 0.0]],
                                index=pd.Index(["Capital", "Labor"], name="factor"),
                                columns=pd.Index(sectors, name="sector"))

        with cm.CGEModel(coords={"sector": sectors}) as model:
            Y = cm.Variable("Y", "sector", description="Output")
            P = cm.Variable("P", "sector", description="Output price")
            K = cm.Variable("K", "sector", description="Capital demand")
            L = cm.Variable("L", "sector", description="Labor demand")
            r = cm.Parameter("r", description="Rental rate of capital")
            w = cm.Parameter("w", description="Wage")
            alpha = cm.Parameter("alpha", "sector", description="Capital share")
            A = cm.Parameter("A", "sector", description="Total factor productivity")
            sam = cm.SymbolicSAM("sam", data=payments)

            CobbDouglas("Production in <dim:sector>",
                        output=Y,
                        output_price=P,
                        factors=[K, L],
                        factor_prices=[r, w],
                        factor_shares=[alpha],
                        tfp=A,
                        factor_mask=[sam.sel(factor="Capital").ne(0.0), True],
                        output_mask=sam.sum("factor").ne(0.0))
    """
    model = modelcontext(model)
    _check_factors_named(factors)
    factor_shares = _complete_factor_shares(factors, factor_prices, factor_shares)
    output_present = _output_present(output, output_mask)
    present = _within_output(_factor_masks(factors, factor_mask, noun="factor"), output_present)

    technology = tfp * reduce(
        mul,
        [
            _cobb_douglas_term(factor, share, is_present)
            for factor, share, is_present in zip(factors, factor_shares, present, strict=True)
        ],
    )
    demands = [
        _quantity_spec(
            name=name,
            relation="demand for",
            quantity=factor,
            price=price,
            value=_where_present(is_present, share * output * output_price, 0.0),
        )
        for factor, price, share, is_present in zip(
            factors, factor_prices, factor_shares, present, strict=True
        )
    ]
    production = _spec_where_present(name, output, technology, output_present)
    return _register_equations(model, [production, *demands])


def CES(
    name: str,
    *,
    output: XTensorVariable,
    output_price: XTensorVariable,
    factors: Sequence[XTensorVariable],
    factor_prices: Sequence[XTensorVariable],
    factor_shares: Sequence[XTensorVariable | float],
    tfp: XTensorVariable | float,
    epsilon: XTensorVariable | float,
    factor_mask: Sequence[FactorMask] | None = None,
    output_mask: FactorMask | None = None,
    model: "CGEModel | None" = None,
) -> tuple[XTensorEquation, ...]:
    r"""
    Register a CES production block on ``model``, or on the active :class:`~cge_modeling.base.cge.CGEModel`.

    The block is the zero-profit condition and one cost-minimizing demand per factor:

    .. math::

        P_Y Y = \sum_i P_i X_i, \qquad P_i X_i = P_i \frac{Y}{A} \left( \frac{\alpha_i P_Y A}{P_i} \right)^{\epsilon}

    Together these hold only when :math:`P_Y` is the CES unit cost, so the zero-profit condition pins the output
    price, and the demands imply the technology
    :math:`Y = A \left( \sum_i \alpha_i X_i^{(\epsilon - 1) / \epsilon} \right)^{\epsilon / (\epsilon - 1)}`.

    Parameters
    ----------
    name : str
        Name of the zero-profit equation. Each demand equation is named ``"{name}: demand for {factor}"``.
    output, output_price : XTensorVariable
        The output :math:`Y` and its price :math:`P_Y`.
    factors, factor_prices : sequence of XTensorVariable
        The factors :math:`X_i`, which must be model objects, and their prices :math:`P_i`, in matching order.
    factor_shares : sequence of XTensorVariable or float
        The shares :math:`\alpha_i`, one per factor. With one share fewer than factors, the last share is one
        minus the sum of the others. A share of zero does not mark an absent factor. Declare absent factors with
        ``factor_mask``.
    tfp : XTensorVariable or float
        Total factor productivity :math:`A`.
    epsilon : XTensorVariable or float
        Elasticity of substitution :math:`\epsilon`.
    factor_mask : sequence of bool or XTensorVariable, optional
        Whether each factor is present, one entry per factor, as a bool or a boolean mask over the factor's dims built
        from data, such as ``sam.sel(...).ne(0)``. An absent factor has zero demand. Calibration cannot determine its
        share, so give it in the calibration data, with NaN for the shares to solve for. Default is None, which marks
        every factor present.
    output_mask : bool or XTensorVariable, optional
        Whether the output is present, as a bool or a boolean mask over the output's dims built from data, such as
        ``sam.sel(...).ne(0)``. Where the output is absent, the zero-profit equation reads ``0 = 0`` and every factor is
        absent, so no equation of the block determines the output price. When the mask comes from data, a
        simulation holds that price at its value in the initial state. Masks on the factors do not remove the
        zero-profit equation, so where every factor is absent, mark the output absent too. Default is None, which marks
        the output present everywhere.
    model : CGEModel, optional
        Model to register the equations on. Default is None, which uses the model of the enclosing ``with`` block.

    Returns
    -------
    equations : tuple of XTensorEquation
        The zero-profit equation, then one demand equation per factor, in factor order.

    Examples
    --------
    Register value added in every sector as a CES aggregate of capital and labor. A ``<dim:sector>`` tag in the
    name gives each sector's equation its own label:

    .. code-block:: python

        import cge_modeling as cm

        from cge_modeling.production_functions import CES

        with cm.CGEModel(coords={"sector": ["Agr", "Ind"]}) as model:
            VA = cm.Variable("VA", "sector", description="Value added")
            P_VA = cm.Variable("P_VA", "sector", description="Price of value added")
            K = cm.Variable("K", "sector", description="Capital demand")
            L = cm.Variable("L", "sector", description="Labor demand")
            r = cm.Parameter("r", description="Rental rate of capital")
            w = cm.Parameter("w", description="Wage")
            alpha = cm.Parameter("alpha", "sector", description="Capital share")
            A = cm.Parameter("A", "sector", description="Total factor productivity")
            sigma = cm.Parameter("sigma", "sector", description="Elasticity of substitution")

            CES("Value added in <dim:sector>",
                output=VA,
                output_price=P_VA,
                factors=[K, L],
                factor_prices=[r, w],
                factor_shares=[alpha],
                tfp=A,
                epsilon=sigma)

        print(model.unpacked_equation_names[:2])
        # ['Value added in Agr', 'Value added in Ind']

    Mask what a SAM shows as empty. Services pay no capital, so ``factor_mask`` keeps their capital demand at zero.
    The nuclear sector has no activity, so ``output_mask`` drops its zero-profit equation. Both masks read the SAM,
    so they follow its values through :func:`~cge_modeling.replace_data`. Calibration cannot determine the share of
    an absent factor or the price of an absent output, so give them, with NaN for the entries to solve for:

    .. code-block:: python

        import numpy as np
        import pandas as pd

        import cge_modeling as cm

        from cge_modeling.production_functions import CES

        sectors = ["Agr", "Ser", "Nuc"]
        payments = pd.DataFrame([[4.0, 0.0, 0.0],
                                 [6.0, 3.0, 0.0]],
                                index=pd.Index(["Capital", "Labor"], name="factor"),
                                columns=pd.Index(sectors, name="sector"))

        with cm.CGEModel(coords={"sector": sectors}) as model:
            VA = cm.Variable("VA", "sector", description="Value added")
            P_VA = cm.Variable("P_VA", "sector", description="Price of value added")
            K = cm.Variable("K", "sector", description="Capital demand")
            L = cm.Variable("L", "sector", description="Labor demand")
            r = cm.Parameter("r", description="Rental rate of capital")
            w = cm.Parameter("w", description="Wage")
            alpha = cm.Parameter("alpha", "sector", description="Capital share")
            VA_bar = cm.Parameter("VA_bar", "sector", description="Demand for value added")
            sam = cm.SymbolicSAM("sam", data=payments)

            CES("Value added in <dim:sector>",
                output=VA,
                output_price=P_VA,
                factors=[K, L],
                factor_prices=[r, w],
                factor_shares=[alpha],
                tfp=1.0,
                epsilon=0.8,
                factor_mask=[sam.sel(factor="Capital").ne(0.0), True],
                output_mask=sam.sum("factor").ne(0.0))
            cm.Equation("Demand for <dim:sector>", VA, VA_bar)

        state = model.calibrate({"VA": payments.sum().values,
                                 "K": payments.loc["Capital"].values,
                                 "L": payments.loc["Labor"].values,
                                 "r": 1.0,
                                 "w": 1.0,
                                 "P_VA": [np.nan, np.nan, 1.0],
                                 "alpha": [np.nan, 0.0, 0.5]})
        print(state["parameters"]["alpha"].values.round(3))
        # [0.318 0.    0.5  ]
    """
    model = modelcontext(model)
    _check_factors_named(factors)
    factor_shares = _complete_factor_shares(factors, factor_prices, factor_shares)

    output_present = _output_present(output, output_mask)
    factor_cost = reduce(
        add, [price * factor for factor, price in zip(factors, factor_prices, strict=True)]
    )
    demands = _ces_quantity_specs(
        name=name,
        relation="demand for",
        output=output,
        output_price=output_price,
        quantities=factors,
        prices=factor_prices,
        shares=factor_shares,
        present=_within_output(_factor_masks(factors, factor_mask, noun="factor"), output_present),
        tfp=tfp,
        epsilon=epsilon,
    )
    zero_profit = _spec_where_present(name, output_price * output, factor_cost, output_present)
    return _register_equations(model, [zero_profit, *demands])


def CET(
    name: str,
    *,
    output: XTensorVariable,
    output_price: XTensorVariable,
    products: Sequence[XTensorVariable],
    product_prices: Sequence[XTensorVariable],
    product_shares: Sequence[XTensorVariable | float],
    tfp: XTensorVariable | float,
    omega: XTensorVariable | float,
    product_mask: Sequence[FactorMask] | None = None,
    output_mask: FactorMask | None = None,
    model: "CGEModel | None" = None,
) -> tuple[XTensorEquation, ...]:
    r"""
    Register a CET transformation block on ``model``, or on the active :class:`~cge_modeling.base.cge.CGEModel`.

    The aggregate output :math:`X` is transformed into products :math:`X_i`, such as exports and domestic sales. The
    block is the zero-profit condition and one revenue-maximizing supply per product:

    .. math::

        P_X X = \sum_i P_i X_i, \qquad
        P_i X_i = P_i \frac{X}{A} \left( \frac{P_i}{\alpha_i P_X A} \right)^{\Omega}

    Together these hold only when :math:`P_X` is the CET unit revenue, so the zero-profit condition pins the
    aggregate price, and the supplies imply the frontier
    :math:`X = A \left( \sum_i \alpha_i X_i^{(\Omega + 1) / \Omega} \right)^{\Omega / (\Omega + 1)}`.

    Parameters
    ----------
    name : str
        Name of the zero-profit equation. Each supply equation is named ``"{name}: supply of {product}"``.
    output, output_price : XTensorVariable
        The aggregate output :math:`X` and its price :math:`P_X`.
    products, product_prices : sequence of XTensorVariable
        The products :math:`X_i`, which must be model objects, and their prices :math:`P_i`, in matching order.
    product_shares : sequence of XTensorVariable or float
        The shares :math:`\alpha_i`, one per product. With one share fewer than products, the last share is one
        minus the sum of the others. A share of zero does not mark an absent product. Declare absent products with
        ``product_mask``. Supply grows without bound as a share falls toward zero, so every present product needs
        a positive share.
    tfp : XTensorVariable or float
        Scale of the frontier :math:`A`.
    omega : XTensorVariable or float
        Elasticity of transformation :math:`\Omega`, which is positive.
    product_mask : sequence of bool or XTensorVariable, optional
        Whether each product is present, one entry per product, as a bool or a boolean mask over the product's dims
        built from data, such as ``sam.sel(...).ne(0)``. An absent product has zero supply. Calibration cannot determine
        its share, so give it in the calibration data, with NaN for the shares to solve for. Default is None, which
        marks every product present.
    output_mask : bool or XTensorVariable, optional
        Whether the output is present, as a bool or a boolean mask over the output's dims built from data, such as
        ``sam.sel(...).ne(0)``. Where the output is absent, the zero-profit equation reads ``0 = 0`` and every product
        is absent, so no equation of the block determines the output price. When the mask comes from data, a
        simulation holds that price at its value in the initial state. Masks on the products do not remove the
        zero-profit equation, so where every product is absent, mark the output absent too. Default is None, which marks
        the output present everywhere.
    model : CGEModel, optional
        Model to register the equations on. Default is None, which uses the model of the enclosing ``with`` block.

    Returns
    -------
    equations : tuple of XTensorEquation
        The zero-profit equation, then one supply equation per product, in product order.

    Examples
    --------
    Split domestic output between exports and domestic sales with a CET frontier:

    .. code-block:: python

        import cge_modeling as cm

        from cge_modeling.production_functions import CET

        with cm.CGEModel() as model:
            X = cm.Variable("X", description="Domestic output")
            P_X = cm.Variable("P_X", description="Price of domestic output")
            E = cm.Variable("E", description="Exports")
            D = cm.Variable("D", description="Domestic sales")
            P_E = cm.Parameter("P_E", description="Export price")
            P_D = cm.Variable("P_D", description="Domestic price")
            beta = cm.Parameter("beta", description="Export share")
            B = cm.Parameter("B", description="Scale of the frontier")
            omega = cm.Parameter("omega", description="Elasticity of transformation")

            CET("Transformation",
                output=X,
                output_price=P_X,
                products=[E, D],
                product_prices=[P_E, P_D],
                product_shares=[beta],
                tfp=B,
                omega=omega)

        print(model.equation_names)
        # ['Transformation', 'Transformation: supply of E', 'Transformation: supply of D']

    Mask the markets a SAM shows as empty. Mining sells only abroad, so ``product_mask`` keeps its domestic supply
    at zero. The nuclear sector sells nothing, so ``output_mask`` drops its zero-profit equation:

    .. code-block:: python

        import pandas as pd

        import cge_modeling as cm

        from cge_modeling.production_functions import CET

        sectors = ["Agr", "Min", "Nuc"]
        sales = pd.DataFrame([[2.0, 5.0, 0.0],
                              [8.0, 0.0, 0.0]],
                             index=pd.Index(["Exports", "Domestic"], name="market"),
                             columns=pd.Index(sectors, name="sector"))

        with cm.CGEModel(coords={"sector": sectors}) as model:
            X = cm.Variable("X", "sector", description="Domestic output")
            P_X = cm.Variable("P_X", "sector", description="Price of domestic output")
            E = cm.Variable("E", "sector", description="Exports")
            D = cm.Variable("D", "sector", description="Domestic sales")
            P_E = cm.Parameter("P_E", "sector", description="Export price")
            P_D = cm.Variable("P_D", "sector", description="Domestic price")
            beta = cm.Parameter("beta", "sector", description="Export share")
            omega = cm.Parameter("omega", description="Elasticity of transformation")
            sam = cm.SymbolicSAM("sam", data=sales)

            CET("Transformation in <dim:sector>",
                output=X,
                output_price=P_X,
                products=[E, D],
                product_prices=[P_E, P_D],
                product_shares=[beta],
                tfp=1.0,
                omega=omega,
                product_mask=[True, sam.sel(market="Domestic").ne(0.0)],
                output_mask=sam.sum("market").ne(0.0))
    """
    model = modelcontext(model)
    _check_factors_named(products)
    product_shares = _complete_factor_shares(products, product_prices, product_shares)

    output_present = _output_present(output, output_mask)
    revenue = reduce(
        add, [price * product for product, price in zip(products, product_prices, strict=True)]
    )
    supplies = _ces_quantity_specs(
        name=name,
        relation="supply of",
        output=output,
        output_price=output_price,
        quantities=products,
        prices=product_prices,
        shares=product_shares,
        present=_within_output(
            _factor_masks(products, product_mask, noun="product"), output_present
        ),
        tfp=tfp,
        epsilon=-omega,
    )
    zero_profit = _spec_where_present(name, output_price * output, revenue, output_present)
    return _register_equations(model, [zero_profit, *supplies])


def DixitStiglitz(
    name: str,
    *,
    output: XTensorVariable,
    output_price: XTensorVariable,
    factor: XTensorVariable,
    factor_price: XTensorVariable,
    factor_dim: str,
    epsilon: XTensorVariable | float,
    factor_share: XTensorVariable | float = 1.0,
    tfp: XTensorVariable | float = 1.0,
    factor_mask: FactorMask | None = None,
    output_mask: FactorMask | None = None,
    model: "CGEModel | None" = None,
) -> tuple[XTensorEquation, ...]:
    r"""
    Register a Dixit-Stiglitz aggregate on ``model``, or on the active :class:`~cge_modeling.base.cge.CGEModel`.

    The varieties are the entries of ``factor`` along ``factor_dim``. The block is the zero-profit condition and the
    demand for each variety:

    .. math::

        P_Y Y = \sum_i P_i X_i, \qquad P_i X_i = P_i \frac{Y}{A} \left( \frac{\alpha_i P_Y A}{P_i} \right)^{\epsilon}

    Together these hold only when :math:`P_Y` is the CES price index, so the zero-profit condition pins the
    aggregate price, and the demands imply the aggregate
    :math:`Y = A \left( \sum_i \alpha_i X_i^{(\epsilon - 1) / \epsilon} \right)^{\epsilon / (\epsilon - 1)}`.

    Parameters
    ----------
    name : str
        Name of the zero-profit equation. The demand equation is named ``"{name}: demand for {factor}"``.
    output, output_price : XTensorVariable
        The aggregate :math:`Y` and its price :math:`P_Y`. Neither may have ``factor_dim``.
    factor, factor_price : XTensorVariable
        The varieties :math:`X_i`, a model object, and their prices :math:`P_i`, indexed by ``factor_dim``.
    factor_dim : str
        The dim along which ``factor`` lists the varieties.
    epsilon : XTensorVariable or float
        Elasticity of substitution :math:`\epsilon`.
    factor_share : XTensorVariable or float, optional
        The shares :math:`\alpha_i`. Default is 1, which with the default ``tfp`` gives the elasticity-only form.
        A share of zero does not mark an absent variety. Declare absent varieties with ``factor_mask``.
    tfp : XTensorVariable or float, optional
        Total factor productivity :math:`A`. Default is 1.
    factor_mask : bool or XTensorVariable, optional
        Whether each variety is present, as a bool or a boolean mask over the dims of ``factor`` built from data, such
        as ``sam.sel(...).ne(0)``. An absent variety has zero demand. Calibration cannot determine its share, so give it
        in the calibration data, with NaN for the shares to solve for. Default is None, which marks every variety
        present.
    output_mask : bool or XTensorVariable, optional
        Whether the output is present, as a bool or a boolean mask over the output's dims built from data, such as
        ``sam.sel(...).ne(0)``. Where the output is absent, the zero-profit equation reads ``0 = 0`` and every variety
        is absent, so no equation of the block determines the output price. When the mask comes from data, a
        simulation holds that price at its value in the initial state. Masks on the varieties do not remove the
        zero-profit equation, so where every variety is absent, mark the output absent too. Default is None, which marks
        the output present everywhere.
    model : CGEModel, optional
        Model to register the equations on. Default is None, which uses the model of the enclosing ``with`` block.

    Returns
    -------
    equations : tuple of XTensorEquation
        The zero-profit equation, then the demand equation.

    Examples
    --------
    Aggregate three varieties of a good, indexed by ``variety``, into one composite with a common elasticity:

    .. code-block:: python

        import cge_modeling as cm

        from cge_modeling.production_functions import DixitStiglitz

        with cm.CGEModel(coords={"variety": ["a", "b", "c"]}) as model:
            Y = cm.Variable("Y", description="Composite good")
            P_Y = cm.Variable("P_Y", description="Price index of the composite")
            X = cm.Variable("X", "variety", description="Demand for each variety")
            P_X = cm.Parameter("P_X", "variety", description="Price of each variety")
            epsilon = cm.Parameter("epsilon", description="Elasticity of substitution")

            DixitStiglitz("Composite good",
                          output=Y,
                          output_price=P_Y,
                          factor=X,
                          factor_price=P_X,
                          factor_dim="variety",
                          epsilon=epsilon)

        print(model.equation_names)
        # ['Composite good', 'Composite good: demand for X']

    Mask the origins a SAM shows as empty. Fuel has no home supply, so ``factor_mask``, built from the whole
    purchase table, keeps that variety at zero. Nobody buys steel, so ``output_mask`` drops its zero-profit
    equation:

    .. code-block:: python

        import pandas as pd

        import cge_modeling as cm

        from cge_modeling.production_functions import DixitStiglitz

        goods = ["Food", "Fuel", "Steel"]
        origins = ["Home", "EU", "Asia"]
        purchases = pd.DataFrame([[5.0, 0.0, 0.0],
                                  [2.0, 4.0, 0.0],
                                  [1.0, 3.0, 0.0]],
                                 index=pd.Index(origins, name="origin"),
                                 columns=pd.Index(goods, name="good"))

        with cm.CGEModel(coords={"good": goods, "origin": origins}) as model:
            Q = cm.Variable("Q", "good", description="Composite of each good")
            P_Q = cm.Variable("P_Q", "good", description="Price index of the composite")
            M = cm.Variable("M", ["origin", "good"], description="Purchases of each good by origin")
            P_M = cm.Parameter("P_M", ["origin", "good"], description="Price of each good by origin")
            epsilon = cm.Parameter("epsilon", description="Elasticity of substitution between origins")
            sam = cm.SymbolicSAM("sam", data=purchases)

            DixitStiglitz("Composite of <dim:good>",
                          output=Q,
                          output_price=P_Q,
                          factor=M,
                          factor_price=P_M,
                          factor_dim="origin",
                          epsilon=epsilon,
                          factor_mask=sam.ne(0.0),
                          output_mask=sam.sum("origin").ne(0.0))
    """
    model = modelcontext(model)
    _check_factors_named([factor])
    _check_without_factor_dim(factor_dim, output=output, output_price=output_price)
    output_present = _output_present(output, output_mask)

    demands = _ces_quantity_specs(
        name=name,
        relation="demand for",
        output=output,
        output_price=output_price,
        quantities=[factor],
        prices=[factor_price],
        shares=[factor_share],
        present=_within_output(
            _factor_masks([factor], None if factor_mask is None else [factor_mask], noun="factor"),
            output_present,
        ),
        tfp=tfp,
        epsilon=epsilon,
    )
    zero_profit = _spec_where_present(
        name, output_price * output, (factor_price * factor).sum(factor_dim), output_present
    )
    return _register_equations(model, [zero_profit, *demands])


def Leontief(
    name: str,
    *,
    output: XTensorVariable,
    output_price: XTensorVariable,
    factors: Sequence[XTensorVariable],
    factor_prices: Sequence[XTensorVariable],
    factor_shares: Sequence[XTensorVariable | float],
    factor_dim: str | Sequence[str | None] | None = None,
    factor_mask: Sequence[FactorMask] | None = None,
    output_mask: FactorMask | None = None,
    model: "CGEModel | None" = None,
) -> tuple[XTensorEquation, ...]:
    r"""
    Register a Leontief production block on ``model``, or on the active :class:`~cge_modeling.base.cge.CGEModel`.

    The block is the zero-profit condition and one demand per factor:

    .. math::

        P_Y Y = \sum_i P_i X_i, \qquad P_i X_i = P_i \alpha_i Y

    The technology :math:`Y = \min_i X_i / \alpha_i` is not registered, because it holds whenever the demands do.

    Parameters
    ----------
    name : str
        Name of the zero-profit equation. Each demand equation is named ``"{name}: demand for {factor}"``.
    output, output_price : XTensorVariable
        The output :math:`Y` and its price :math:`P_Y`.
    factors, factor_prices : sequence of XTensorVariable
        The factors :math:`X_i`, which must be model objects, and their prices :math:`P_i`, in matching order.
    factor_shares : sequence of XTensorVariable or float
        The input-output coefficients :math:`\alpha_i`, one per factor.
    factor_dim : str, sequence of str or None, or None, optional
        The dim of each factor that indexes its inputs, summed over in the zero-profit condition. For an
        input-output matrix ``X(i, j)`` with output ``Y(j)``, pass ``factors=[X]`` and ``factor_dim="i"``. A
        single str or None applies to every factor. A sequence gives one entry per factor, so goods inputs
        ``X(i, j)`` and energy inputs ``X_E(k, j)`` enter one block as ``factors=[X, X_E]`` and
        ``factor_dim=["i", "k"]``. Every dim of a factor cost that is not summed must be a dim of the output.
        Default is None, for factors that each enter as one input.
    factor_mask : sequence of bool or XTensorVariable, optional
        Whether each factor is present, one entry per factor, as a bool or a boolean mask over the factor's dims built
        from data, such as ``sam.sel(...).ne(0)``. An absent factor has zero demand. Calibration cannot determine its
        share, so give it in the calibration data, with NaN for the shares to solve for. Default is None, which marks
        every factor present.
    output_mask : bool or XTensorVariable, optional
        Whether the output is present, as a bool or a boolean mask over the output's dims built from data, such as
        ``sam.sel(...).ne(0)``. Where the output is absent, the zero-profit equation reads ``0 = 0`` and every factor is
        absent, so no equation of the block determines the output price. When the mask comes from data, a
        simulation holds that price at its value in the initial state. Masks on the factors do not remove the
        zero-profit equation, so where every factor is absent, mark the output absent too. Default is None, which marks
        the output present everywhere.
    model : CGEModel, optional
        Model to register the equations on. Default is None, which uses the model of the enclosing ``with`` block.

    Returns
    -------
    equations : tuple of XTensorEquation
        The zero-profit equation, then one demand equation per factor, in factor order.

    Examples
    --------
    Register the intermediate input block of an input-output table, where ``X(i, j)`` is the input of good ``i``
    used by sector ``j``. Passing ``factor_dim="i"`` sums the input costs over ``i`` in the zero-profit condition:

    .. code-block:: python

        import cge_modeling as cm

        from cge_modeling.production_functions import Leontief

        goods = ["Agr", "Ind"]
        with cm.CGEModel(coords={"i": goods, "j": goods}) as model:
            Z = cm.Variable("Z", "j", description="Intermediate input bundle of each sector")
            P_Z = cm.Variable("P_Z", "j", description="Price of the bundle")
            X = cm.Variable("X", ["i", "j"], description="Input of good i used by sector j")
            P = cm.Parameter("P", "i", description="Price of each good")
            a = cm.Parameter("a", ["i", "j"], description="Input-output coefficients")

            Leontief("Intermediate bundle in <dim:j>",
                     output=Z,
                     output_price=P_Z,
                     factors=[X],
                     factor_prices=[P],
                     factor_shares=[a],
                     factor_dim="i")

        print(model.equation_names)
        # ['Intermediate bundle in <dim:j>', 'Intermediate bundle in <dim:j>: demand for X']

    Mask the empty cells of an input-output table. ``factor_mask``, built from the whole table, keeps each empty
    input at zero. The nuclear sector buys no intermediate inputs, so ``output_mask`` drops its zero-profit
    equation:

    .. code-block:: python

        import pandas as pd

        import cge_modeling as cm

        from cge_modeling.production_functions import Leontief

        goods = ["Agr", "Ind", "Nuc"]
        flows = pd.DataFrame([[1.0, 2.0, 0.0],
                              [0.0, 3.0, 0.0],
                              [0.0, 0.0, 0.0]],
                             index=pd.Index(goods, name="i"),
                             columns=pd.Index(goods, name="j"))

        with cm.CGEModel(coords={"i": goods, "j": goods}) as model:
            Z = cm.Variable("Z", "j", description="Intermediate input bundle of each sector")
            P_Z = cm.Variable("P_Z", "j", description="Price of the bundle")
            X = cm.Variable("X", ["i", "j"], description="Input of good i used by sector j")
            P = cm.Parameter("P", "i", description="Price of each good")
            a = cm.Parameter("a", ["i", "j"], description="Input-output coefficients")
            sam = cm.SymbolicSAM("sam", data=flows)

            Leontief("Intermediate bundle in <dim:j>",
                     output=Z,
                     output_price=P_Z,
                     factors=[X],
                     factor_prices=[P],
                     factor_shares=[a],
                     factor_dim="i",
                     factor_mask=[sam.ne(0.0)],
                     output_mask=sam.sum("i").ne(0.0))
    """
    model = modelcontext(model)
    _check_factors_named(factors)
    _check_one_per_factor(factors, noun="factor", price=factor_prices, share=factor_shares)
    if factor_dim is None or isinstance(factor_dim, str):
        factor_dims = [factor_dim] * len(factors)
    else:
        factor_dims = list(factor_dim)
        _check_one_per_factor(factors, noun="factor", factor_dim=factor_dims)

    output_present = _output_present(output, output_mask)
    output_value = output_price * output
    factor_costs = []
    for factor, price, dim in zip(factors, factor_prices, factor_dims, strict=True):
        cost = price * factor
        if dim is not None:
            if dim not in cost.type.dims:
                raise ValueError(f"Factor {factor.name} has no dim {dim!r} to sum over.")
            cost = cost.sum(dim)
        extra_dims = [d for d in cost.type.dims if d not in output_value.type.dims]
        if extra_dims:
            raise ValueError(
                f"The cost of factor {factor.name} has dims {extra_dims} that the output does not; pass them as "
                "its factor_dim."
            )
        factor_costs.append(cost)

    demands = [
        _quantity_spec(
            name=name,
            relation="demand for",
            quantity=factor,
            price=price,
            value=_where_present(is_present, price * share * output, 0.0),
        )
        for factor, price, share, is_present in zip(
            factors,
            factor_prices,
            factor_shares,
            _within_output(_factor_masks(factors, factor_mask, noun="factor"), output_present),
            strict=True,
        )
    ]
    zero_profit = _spec_where_present(name, output_value, reduce(add, factor_costs), output_present)
    return _register_equations(model, [zero_profit, *demands])
