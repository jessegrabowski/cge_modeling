import numpy as np
import pandas as pd
import pytensor.xtensor.math as pxm
import scipy.sparse as sp

import cge_modeling as cm

from cge_modeling import CGEModel, SymbolicSAM
from cge_modeling.compile.cache import clear_compile_cache
from cge_modeling.compile.pytensor import data_values, system_with_data_input
from cge_modeling.compile.structure import model_structure


def absent_price_model(goods=("a", "b"), with_total=False):
    """The household buys every good but the last, so nothing determines the last good's price."""
    bought = np.arange(len(goods), 0, -1, dtype=float)
    bought[-1] = 0.0
    purchases = pd.DataFrame(
        bought[:, None],
        index=pd.Index(list(goods), name="i"),
        columns=pd.Index(["household"], name="buyer"),
    )
    with CGEModel(coords={"i": list(goods)}) as model:
        x = cm.Variable("x", dims="i")
        p = cm.Variable("p", dims="i")
        c = cm.Parameter("c", dims="i")
        active = SymbolicSAM("sam", data=purchases).sel(buyer="household").ne(0.0)
        cm.Equation("Supply of <dim:i>", x, c)
        cm.Equation("Price of <dim:i>", pxm.where(active, p * x, 1.0), 1.0)
        if with_total:
            cm.Equation("Total", cm.Variable("total"), x.sum("i"))
    return model


def structure_of(model):
    system, variables, parameters, data = system_with_data_input(model)
    return model_structure(system, variables, parameters, data, data_values(model))


def test_structure_pins_the_price_its_data_leave_undetermined():
    structure = structure_of(absent_price_model())
    pinned, unpinned = (
        sp.csc_matrix(
            (np.ones(layout.indices.size, dtype=bool), layout.indices, layout.indptr),
            shape=layout.shape,
        ).toarray()
        for layout in (structure.layout, structure.unpinned_layout)
    )

    np.testing.assert_array_equal(structure.equations, [3])
    np.testing.assert_array_equal(structure.unknowns, [3])
    np.testing.assert_array_equal(pinned[3], np.eye(4, dtype=bool)[3])
    np.testing.assert_array_equal(unpinned[3], np.zeros(4, dtype=bool))
    np.testing.assert_array_equal(pinned[:3], unpinned[:3])
    assert not structure.pinned.flags.writeable


def test_a_dense_row_compresses_a_pinned_structure_in_reverse_mode():
    structure = structure_of(absent_price_model(goods=("a", "b", "c", "d", "e"), with_total=True))

    assert structure.layout.mode == "reverse"
    np.testing.assert_array_equal(structure.equations, [9])
    np.testing.assert_array_equal(structure.unknowns, [9])


def test_structure_is_computed_once_for_each_value_of_the_data_until_the_cache_is_cleared():
    model = absent_price_model()
    all_present = cm.replace_data(model, {"sam": np.array([[3.0], [2.0]])})
    first = structure_of(model)

    assert structure_of(absent_price_model()) is first
    assert structure_of(all_present) is not first
    assert not structure_of(all_present).pinned.any()

    clear_compile_cache()
    assert structure_of(model) is not first
