Gaudi2 kernels and runtime
==========================

Generate the kernels of a model, launch them on the card and inspect the pieces that :class:`turbomace.gaudi.GaudiModel`
is built from. See :doc:`gaudi` for the public classes.

.. contents:: On this page
   :local:
   :depth: 1

turbomace.gaudi.model
---------------------

.. automodule:: turbomace.gaudi.model
   :members:
   :exclude-members: GaudiModel

.. py:data:: SUPPORTED_OPS

   Program operations that :class:`~turbomace.gaudi.GaudiModel` runs, on the card or once per element set on the host.

.. py:data:: SUPPORTED_ACTS

   Activation functions with a kernel for the card.

.. py:data:: CONV_U_BUDGET

   Largest number of 256-byte intermediate vectors that a convolution's receiver pass keeps in vector local memory.
   :func:`split_wide_convs` splits wider convolutions.

.. py:data:: GATHER_MIN_ROWS

   Row count from which :func:`take_rows` uses several threads.

.. py:data:: NODE_BUCKET_SHIFT

   Granularity of the padded atom counts: multiples of 2^(floor(log2 n) - ``NODE_BUCKET_SHIFT``).

turbomace.gaudi.md_device
-------------------------

.. automodule:: turbomace.gaudi.md_device
   :members:

turbomace.gaudi.d3
------------------

.. automodule:: turbomace.gaudi.d3
   :members:

.. py:data:: BOHR

   Bohr radius in Å.

.. py:data:: HARTREE

   Hartree energy in eV.

.. py:data:: REC_W

   Number of floats in the record that the kernels load for each site.

turbomace.gaudi.multi
---------------------

.. currentmodule:: turbomace.gaudi.multi

.. autofunction:: pack_structures

.. autofunction:: unpack_structures

.. autofunction:: chunk_by_atoms

turbomace.gaudi.runtime
-----------------------

.. automodule:: turbomace.gaudi.runtime
   :members:
   :exclude-members: GaudiError, GaudiOutOfMemory

turbomace.gaudi.gen_conv
------------------------

.. automodule:: turbomace.gaudi.gen_conv
   :members:

.. py:data:: ORDERS

   Instruction orders that :func:`generate_backward_recv` can emit.

.. py:data:: Z_MAX_ELEMENTS

   Most elements for which a convolution can use the kernels of :func:`generate_species_z`.

turbomace.gaudi.gen_symcon
--------------------------

.. automodule:: turbomace.gaudi.gen_symcon
   :members:

.. py:data:: BODY_BUDGET

   Estimated operations per kernel body above which a contraction is split into parts. Longer bodies do not fit the
   instruction cache.

.. py:data:: WF_MAX_PAIRS

   Most (component, monomial) pairs in one weights-first forward kernel.

.. py:data:: WF_BWD_MONOS

   Most monomials in one weights-first backward kernel.

.. py:data:: WF_CHAINS

   Most independent partial sums per output in a weights-first forward kernel.

.. py:data:: WF_MAX_LIVE

   Limit on the partial sums that a weights-first forward kernel keeps over all its outputs.

.. py:data:: WF_HORNER

   Factor shared components out of the monomials in the weights-first kernels.

turbomace.gaudi.gen_geom
------------------------

.. automodule:: turbomace.gaudi.gen_geom
   :members:

turbomace.gaudi.gen_node
------------------------

.. automodule:: turbomace.gaudi.gen_node
   :members:

turbomace.gaudi.harmonics
-------------------------

.. automodule:: turbomace.gaudi.harmonics
   :members:

turbomace.gaudi.tune
--------------------

.. automodule:: turbomace.gaudi.tune
   :members:

.. py:data:: NS_PER_BUNDLE

   Measured time in ns per edge and static bundle, used by :func:`stats`.
