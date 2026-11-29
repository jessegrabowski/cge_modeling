Solvers
=======

.. currentmodule:: cge_modeling.solvers.sparse_root

.. autosummary::
    :toctree: generated/

    sparse_root
    default_root_solver

Line search presets
-------------------

.. autosummary::
    :toctree: generated/

    newton_armijo
    newton_nonmonotone
    chord
    inexact_newton_krylov

Trust region solvers
--------------------

.. autosummary::
    :toctree: generated/

    LevenbergMarquardt
    SparseDogleg
    GaussNewtonTrustRegion

Line search components
----------------------

.. autosummary::
    :toctree: generated/

    LineSearchSolver
    NewtonDirection
    ChordDirection
    KrylovDirection
    ArmijoBacktracking
    NonmonotoneBacktracking
