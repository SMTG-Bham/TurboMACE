turbomace.pimd
==============

Batched path-integral molecular dynamics (:doc:`../../guide/pimd`).

.. automodule:: turbomace.pimd
   :members:
   :show-inheritance:

.. currentmodule:: turbomace.pimd

.. py:data:: LOG_DTYPE

   NumPy record layout for a standard fixed-cell PIMD log.

Building blocks
---------------

Import these helpers from their listed submodules.

.. autofunction:: turbomace.pimd.analysis.mbar
.. autofunction:: turbomace.pimd.analysis.wham
.. autofunction:: turbomace.pimd.analysis.overlap_matrix
.. autofunction:: turbomace.pimd.analysis.harmonic_bias
.. autofunction:: turbomace.pimd.eco.eco_fit
.. autofunction:: turbomace.pimd.isotopes.mass_path
.. autofunction:: turbomace.pimd.rpmd.autocorrelation
.. autofunction:: turbomace.pimd.rpmd.langevin_kernel
.. autofunction:: turbomace.pimd.rpmd.deconvolve

.. autoclass:: turbomace.pimd.forces.Contraction
   :members:

For more building blocks see :doc:`pimd-sampling`, :doc:`pimd-analysis` and :doc:`pimd-restarts`.

turbomace.units
---------------

.. automodule:: turbomace.units
   :members:
