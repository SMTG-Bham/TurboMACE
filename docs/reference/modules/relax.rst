turbomace.relax
===============

Batched structure relaxation (:doc:`../../guide/relax`). The constraint classes that this package re-exports
are documented in :doc:`constraints`.

See :doc:`relax-internals` for lower-level operations.

.. contents:: On this page
   :local:
   :depth: 1

.. automodule:: turbomace.relax
   :no-members:

Run a relaxation and read results
---------------------------------

.. autoclass:: Relaxation

.. autoclass:: RelaxResult

.. autoclass:: RelaxStats

Cell filters
------------

.. autoclass:: NoCell

.. autoclass:: ExpCell

.. autoclass:: FrechetCell

.. autoclass:: StrainCell

.. autoclass:: UnitCell

.. autoclass:: CellFilter

Optimizers
----------

.. autoclass:: LBFGS

.. autoclass:: BFGS

.. autoclass:: FIRE

.. autoclass:: FIRE2

.. autoclass:: MDMin

.. autoclass:: GradientDescent

.. autoclass:: CellAwareBFGS

.. autoclass:: GPMin

.. autoclass:: RFO

.. autoclass:: TrustRegionQuasiNewton

.. autoclass:: Optimizer

.. autoclass:: StepContext

Line search
-----------

.. autoclass:: LBFGSLineSearch

.. autoclass:: BFGSLineSearch

.. autoclass:: ConjugateGradient

.. autoclass:: LineSearchOptimizer

Preconditioning
---------------

.. autoclass:: PreconLBFGS

.. autoclass:: PreconFIRE

.. autoclass:: Exp

.. autoclass:: Preconditioner
