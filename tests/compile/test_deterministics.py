import numpy as np

from cge_modeling import CGEModel
from cge_modeling import model as cm
from cge_modeling.compile.deterministics import compile_batched_deterministics


def test_batched_deterministics_match_each_state_evaluated_alone():
    with CGEModel(coords={"i": ["a", "b"]}) as model:
        P = cm.Variable("P", dims="i")
        w = cm.Parameter("w")
        cm.Equation("prices", P, w)
        expressions = [(P * w).sum("i"), P / w]

    inputs = [P.owner.inputs[0], w.owner.inputs[0]]
    f = compile_batched_deterministics(expressions=expressions, inputs=inputs)

    rng = np.random.default_rng(0)
    prices = rng.uniform(1.0, 2.0, size=(5, 2))
    wages = rng.uniform(1.0, 2.0, size=5)
    total, relative = f(prices, wages)

    np.testing.assert_allclose(total, (prices * wages[:, None]).sum(axis=1))
    np.testing.assert_allclose(relative, prices / wages[:, None])
