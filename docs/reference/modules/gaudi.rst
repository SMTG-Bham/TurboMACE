turbomace.gaudi
===============

Run models on Intel Gaudi2 cards. The backend is in development. See :doc:`../../guide/gaudi` for requirements,
supported models and measurements. ``turbomace.load(..., device="hpu")`` returns a :class:`GaudiModel`.

.. contents:: On this page
   :local:
   :depth: 1

.. currentmodule:: turbomace.gaudi

One card
--------

.. autoclass:: GaudiModel
   :members:

Several cards
-------------

.. autoclass:: MultiHPU
   :members:

.. currentmodule:: turbomace.gaudi.multi

.. autofunction:: assigned_cards

.. autofunction:: cpu_shares

.. autofunction:: caller_reserve

.. autofunction:: pin_rank

.. autofunction:: work_estimate

.. py:data:: EDGE_COST

   Card time of one edge relative to one atom, used by :func:`work_estimate`.

Errors
------

.. currentmodule:: turbomace.gaudi.runtime

.. autoexception:: GaudiError

.. autoexception:: GaudiOutOfMemory
