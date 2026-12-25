turbomace.neighbors
===================

.. contents:: On this page
   :local:
   :depth: 1

.. automodule:: turbomace.neighbors
   :no-members:

Build graphs and neighbour lists
--------------------------------

.. autofunction:: build_graph

.. autofunction:: batched_neighbor_list

.. autofunction:: image_shifts

Neighbour-list backends
-----------------------

.. autodata:: NEIGHBOR_BACKENDS

.. autofunction:: check_neighbor_backend

.. autofunction:: cuda_neighbor_list

.. autofunction:: metal_neighbor_list

.. autofunction:: torchsim_neighbor_list

Reuse graphs with a neighbour-list skin
---------------------------------------

.. autoclass:: SkinGraphBuilder

.. autofunction:: call_atoms

.. autofunction:: resolve_skin

.. autofunction:: packed_skin

.. py:data:: PACKED_SKIN_GPUS

   Compute capabilities of the NVIDIA GPUs that use :func:`packed_skin` by default: A100 (8.0) and B200 (10.0).

.. autofunction:: check_skin

.. autofunction:: skin_reference

.. autofunction:: skin_bound
