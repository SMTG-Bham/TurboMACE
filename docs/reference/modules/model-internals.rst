Model programs and export helpers
=================================

Inspect program fields, lower a program into an engine, or work with individual exporter passes.

turbomace.electrostatics
------------------------

.. currentmodule:: turbomace.electrostatics

.. py:data:: COULOMB

   Coulomb prefactor in eV Å for charges in units of the elementary charge.

turbomace.embedding
-------------------

.. currentmodule:: turbomace.embedding

.. py:data:: DEFAULTS

   Default input values keyed by feature name.

.. py:data:: ALIASES

   Alternative names for system-level embedding inputs.

turbomace.export.les
--------------------

.. currentmodule:: turbomace.export.les

.. autofunction:: coulomb_constant

.. autoclass:: LesExporter
   :members:

turbomace.export.mace_export
----------------------------

.. currentmodule:: turbomace.export.mace_export

.. py:data:: SUPPORTED_MODELS

   Model class names recognized by the checkpoint exporter.

.. py:data:: RESIDUAL_BLOCKS

   Residual interaction block class names.

.. py:data:: PLAIN_BLOCKS

   Non-residual interaction block class names.

.. py:data:: DENSITY_BLOCKS

   Density-normalized interaction block class names.

.. py:data:: NONLINEAR_BLOCKS

   Nonlinear interaction block class names.

.. py:data:: ATT_BLOCKS

   Attention interaction block class names.

turbomace.export.polar
----------------------

.. currentmodule:: turbomace.export.polar

.. py:data:: MODES

   Periodicity modes accepted by the polar exporter.

.. py:data:: CUBIC_MADELUNG

   Madelung constant used in the cubic molecule-in-box correction.

.. autoclass:: PolarExporter
   :members:

turbomace.lowering
------------------

.. currentmodule:: turbomace.lowering

.. py:data:: RESERVED

   Engine value IDs for spherical harmonics, edge lengths and the radial basis.

.. autofunction:: lower

.. autofunction:: fuse_nl_gate

turbomace.neighbors
-------------------

.. currentmodule:: turbomace.neighbors

.. py:data:: ASE_INNER_DELAY

   Number of calls on the original ASE neighbour list before the usual
   shorter-list trial. A delayed trial can override this value for its list.

.. py:data:: ASE_INNER_LIMIT

   Exclusive upper atom count for the small-system ASE neighbour-list policy.
   The outer skin still depends on :data:`AUTO_SKIN_ATOMS`.

.. py:data:: ASE_WIDER_SKINS

   Candidate skin widths in Å for an automatic fixed-cell list that misses
   on its first reuse. The calculator tests 0.625, 0.75, 1 and 1.25 Å at
   the original reference positions. The first width also serves as a
   shorter alternative to a 1 Å list on a small system.

.. py:data:: AUTO_SKIN_ATOMS

   Atom-count threshold for choosing the automatic CUDA neighbour-list skin.

.. py:data:: PACKED_SKIN
             PACKED_SKIN_NEIGHBOURS

   Widest automatic skin (Å) where the CUDA engine reads only the edges inside the cutoff, and the largest average
   number of neighbours per atom that this skin may give the list.

.. py:data:: PACKED_SKIN_GPUS

   Compute capabilities, as (major, minor), of the GPUs that use this skin by default.

turbomace.polar
---------------

.. currentmodule:: turbomace.polar

.. py:data:: KEYS

   Accepted system input keys for charge, spin and field.

.. py:data:: DEFAULTS

   Default input values keyed by feature name.

.. py:data:: OPEN_CELLS

   Open-cell conventions accepted for polar models.

turbomace.program
-----------------

.. currentmodule:: turbomace.program

.. py:data:: FORMAT_VERSION

   Version of the serialized program format.

.. py:data:: Irreps

   Irreducible representations encoded as lists of multiplicity, angular momentum and parity.

turbomace.reference.alchemical
------------------------------

.. currentmodule:: turbomace.reference.alchemical

.. autoclass:: AlchemicalStructure(program, atoms, *, reference_element, candidates, max_joint_states=256)
   :members:

turbomace.reference.executor
----------------------------

.. currentmodule:: turbomace.reference.executor

.. autofunction:: poly_cutoff

   Evaluate the polynomial cutoff envelope of order ``p`` at each distance. The value is zero at and beyond ``r_max``.
