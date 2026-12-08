turbomace.reference
===================

Pure-torch reference executor of an op program, for validation and the training path
(:doc:`../../guide/training`). Slow: never on a fast path. The names below are importable from
``turbomace.reference``.

.. automodule:: turbomace.reference

.. autoclass:: turbomace.reference.executor.ReferenceExecutor
   :members: energy

.. autofunction:: turbomace.reference.executor.compute

.. autofunction:: turbomace.reference.executor.compute_atoms

.. autoclass:: turbomace.reference.alchemical.AlchemicalReference(program, atoms, **kwargs)
   :members:
