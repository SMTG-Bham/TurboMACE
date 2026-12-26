Gaudi2 kernels and schedules
============================

Generate the TPC-C kernels of an exported model and choose how they are divided and launched. These helpers change
with the backend, which is in development. See :doc:`gaudi` for the public classes.

.. contents:: On this page
   :local:
   :depth: 1

turbomace.gaudi.model
---------------------

.. currentmodule:: turbomace.gaudi.model

.. py:data:: SUPPORTED_OPS

   Operations of an exported program that the backend evaluates.

.. py:data:: SUPPORTED_ACTS

   Activation functions with a kernel.

.. py:data:: CONV_U_BUDGET

   Vectors of 256 bytes that a receiver pass may keep in the vector local memory.

.. py:data:: NODE_BUCKET_SHIFT

   Granularity of the atom-count buckets that share compiled recipes: a bucket is a multiple of
   ``2 ** (floor(log2(n)) - NODE_BUCKET_SHIFT)``.

.. py:data:: GATHER_MIN_ROWS

   Rows from which :func:`take_rows` divides a gather between host threads.

.. autofunction:: check_program

.. autofunction:: pad_channels

.. autofunction:: split_wide_convs

.. autofunction:: conv_max_channels

.. autofunction:: is_pair_radial

.. autofunction:: spline_table

.. autofunction:: hidden_table

.. autofunction:: balanced_chunks

.. autofunction:: take_rows

.. autofunction:: zbl_edges

.. autoclass:: GaudiConv

.. autoclass:: GaudiSymcon

.. autoclass:: GaudiLinear

.. autoclass:: GaudiFused

turbomace.gaudi.gen_geom
------------------------

.. currentmodule:: turbomace.gaudi.gen_geom

.. autofunction:: generate_geometry

.. autofunction:: generate_spline_loc

.. autofunction:: generate_dvec

.. autofunction:: generate_dvec_rows

.. autofunction:: generate_forces

.. autofunction:: generate_f32_to_i32

.. autofunction:: strided_permutation

.. autofunction:: host_reference

turbomace.gaudi.gen_conv
------------------------

.. currentmodule:: turbomace.gaudi.gen_conv

.. py:data:: ORDERS

   Orders in which the receiver pass can emit its arithmetic. :func:`turbomace.gaudi.tune.best_backward_recv`
   compares them.

.. py:data:: Z_MAX_ELEMENTS

   Largest number of elements in a structure for the element-factorised path.

.. autoclass:: Instr

.. autoclass:: ConvSpec

.. autofunction:: spec_from_program

.. autofunction:: generate_forward

.. autofunction:: generate_backward_recv

.. autofunction:: recv_args

.. autofunction:: backward_terms

.. autofunction:: generate_segment_sum

.. autofunction:: generate_radial_hidden

.. autofunction:: strided_slots

.. autofunction:: generate_species_z

.. autofunction:: generate_species_z_recv

.. autofunction:: species_z_rows

.. autofunction:: transposing_reduction

.. autofunction:: reduce_lanes

.. autofunction:: reduce_masks

.. autofunction:: shuffle_patterns

.. autofunction:: broadcast_patterns

.. autofunction:: y_broadcast

turbomace.gaudi.gen_symcon
--------------------------

.. currentmodule:: turbomace.gaudi.gen_symcon

.. py:data:: BODY_BUDGET

   Estimated operations in one kernel body. Longer bodies miss the instruction cache, so a contraction is
   divided into parts below this budget.

.. py:data:: WF_MAX_PAIRS

   Largest number of ``(M, monomial)`` pairs in one weights-first kernel.

.. py:data:: WF_CHAINS

   Independent partial sums per output of a weights-first kernel, so that their additions overlap.

.. py:data:: WF_MAX_LIVE

   Largest number of partial sums that a weights-first kernel holds in registers.

.. py:data:: WF_HORNER

   Whether weights-first kernels factor shared leading variables out of the monomials.

.. py:data:: WF_BWD_MONOS

   Largest number of monomials in one weights-first backward kernel.

.. autoclass:: SymconBlock

.. autoclass:: SymconSpec

.. autofunction:: symcon_spec

.. autofunction:: forward_parts

.. autofunction:: backward_parts

.. autofunction:: generate_symcon_forward

.. autofunction:: generate_symcon_forward_part

.. autofunction:: generate_symcon_backward

.. autofunction:: block_weights

.. autofunction:: spread_order

.. autofunction:: wf_pairs

.. autofunction:: wf_table

.. autofunction:: wf_parts

.. autofunction:: wf_bwd_parts

.. autofunction:: generate_symcon_forward_wf

.. autofunction:: generate_symcon_backward_wf

turbomace.gaudi.gen_node
------------------------

.. currentmodule:: turbomace.gaudi.gen_node

.. autofunction:: flat_space

.. autofunction:: row_space

.. autofunction:: generate_add

.. autofunction:: generate_mul

.. autofunction:: generate_fill

.. autofunction:: generate_act

.. autofunction:: generate_gather

.. autofunction:: generate_bias_add

.. autofunction:: generate_row_scale

.. autofunction:: generate_gate

.. autofunction:: generate_gate_backward

turbomace.gaudi.d3
------------------

.. currentmodule:: turbomace.gaudi.d3

.. py:data:: BOHR

   Bohr radius in angstrom.

.. py:data:: HARTREE

   Hartree energy in eV.

.. py:data:: REC_W

   Floats in the record of one site.

.. autoclass:: GaudiD3

.. autofunction:: supported

.. autofunction:: image_sites

.. autofunction:: clusters_of

.. autofunction:: generate_cn

.. autofunction:: generate_weights

.. autofunction:: generate_wgather

.. autofunction:: generate_pair

.. autofunction:: generate_psum

.. autofunction:: generate_gather

.. autofunction:: generate_rev

turbomace.gaudi.md_device kernels
---------------------------------

.. currentmodule:: turbomace.gaudi.md_device

.. autofunction:: generate_kick

.. autofunction:: generate_kick_langevin

.. autofunction:: generate_kick_scaled

turbomace.gaudi.harmonics
-------------------------

.. currentmodule:: turbomace.gaudi.harmonics

.. autofunction:: spherical_harmonics

.. autoclass:: SphericalHarmonics

.. autofunction:: coefficients

.. autofunction:: symmetric_tensors

turbomace.gaudi.tune
--------------------

.. currentmodule:: turbomace.gaudi.tune

.. py:data:: NS_PER_BUNDLE

   Measured nanoseconds per edge for each instruction bundle of the edge loop, on 24 TPCs.

.. autofunction:: best_backward_recv

.. autofunction:: best_backward_recv_r1

.. autofunction:: count_source

.. autofunction:: bundles

.. autofunction:: stats
