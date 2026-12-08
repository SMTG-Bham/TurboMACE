turbomace.pimd
==============

Batched path-integral molecular dynamics (:doc:`../../guide/pimd`).

.. automodule:: turbomace.pimd
   :members:
   :show-inheritance:

Building blocks
---------------

Not part of the top-level namespace (#101); import them from their submodules.

.. currentmodule:: turbomace.pimd

.. autofunction:: turbomace.pimd.analysis.mbar
.. autofunction:: turbomace.pimd.analysis.wham
.. autofunction:: turbomace.pimd.analysis.overlap_matrix
.. autofunction:: turbomace.pimd.analysis.harmonic_bias
.. autofunction:: turbomace.pimd.eco.eco_fit
.. autofunction:: turbomace.pimd.isotopes.mass_path
.. autofunction:: turbomace.pimd.rpmd.autocorrelation
.. autofunction:: turbomace.pimd.rpmd.langevin_kernel
.. autofunction:: turbomace.pimd.rpmd.deconvolve

The public :class:`turbomace.pimd.PlumedBias` and :class:`turbomace.pimd.Contraction` are documented above.

Other implementation helpers live in the corresponding
`PIMD source modules <https://github.com/SMTG-Bham/TurboMACE/tree/main/python/turbomace/pimd>`_.

turbomace.units
---------------

.. automodule:: turbomace.units
   :members:
