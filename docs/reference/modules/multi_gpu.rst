turbomace.multi_gpu
===================

:class:`turbomace.MultiGPU` is documented on the :doc:`turbomace` page. See :doc:`../../guide/multi-gpu`.

Independent inference batches support CUDA or HIP devices of one backend. Native MD and
relaxation dispatch are CUDA-only. Splitting one structure across ranks is a separate API:
:doc:`domain_decomposition`.

.. automodule:: turbomace.multi_gpu
   :members:
   :exclude-members: MultiGPU
   :show-inheritance:
