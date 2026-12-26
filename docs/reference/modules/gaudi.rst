Intel Gaudi2
============

Evaluate models and run dynamics on Gaudi2 cards. The backend is in development. See :doc:`../../guide/gaudi`.

.. currentmodule:: turbomace.gaudi

.. autoclass:: GaudiModel

.. autoclass:: GaudiPolarModel

.. autoclass:: MultiHPU

turbomace.gaudi.md_device
-------------------------

Integrate on the card, with positions and velocities in its memory between steps.

.. currentmodule:: turbomace.gaudi.md_device

.. autofunction:: nve

.. autofunction:: nvt

.. autofunction:: fire

turbomace.gaudi.runtime
-----------------------

.. currentmodule:: turbomace.gaudi.runtime

.. autoexception:: GaudiError

.. autoexception:: GaudiOutOfMemory

.. autofunction:: runtime

.. autoclass:: Runtime

.. autoclass:: Buffers

.. autofunction:: lib_dir

.. autofunction:: cache_dir

.. autofunction:: tpc_clang

.. autofunction:: tune_host_malloc

turbomace.gaudi.multi
---------------------

Divide a batch and the job's CPU cores between the worker processes of
:class:`~turbomace.gaudi.MultiHPU`.

.. currentmodule:: turbomace.gaudi.multi

.. py:data:: EDGE_COST

   Estimated card work of one edge relative to one atom, used to divide a batch.

.. autofunction:: assigned_cards

.. autofunction:: work_estimate

.. autofunction:: chunk_by_atoms

.. autofunction:: cpu_shares

.. autofunction:: caller_reserve

.. autofunction:: pin_rank

.. autofunction:: pack_structures

.. autofunction:: unpack_structures
