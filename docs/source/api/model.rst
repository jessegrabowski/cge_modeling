Model
=====

.. currentmodule:: cge_modeling.base.cge

.. autosummary::
    :toctree: generated/

    CGEModel

Model components
----------------

.. currentmodule:: cge_modeling.model

.. autosummary::
    :toctree: generated/

    Variable
    Parameter
    Equation
    Deterministic
    compute_deterministics
    replace_data

Compile options
---------------

.. currentmodule:: cge_modeling.compile.sparse

.. autosummary::
    :toctree: generated/

    SuperLU
    UMFPACK

Compile cache
-------------

.. currentmodule:: cge_modeling.compile.cache

.. autosummary::
    :toctree: generated/

    compile_pytensor_function
    cached_for_graph_and_data
    clear_compile_cache
    compile_cache_info
