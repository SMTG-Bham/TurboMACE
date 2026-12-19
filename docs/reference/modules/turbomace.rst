turbomace
=========

The names most scripts need are importable from the top-level package: ``import turbomace as tm`` and then
``tm.load(...)``, ``tm.MultiGPU``, ``tm.Dispersion``. They are documented here; the other members of their
modules are on the module pages.

``tm.Vibrations`` / ``tm.Phonons`` and their result/statistics classes are loaded lazily;
their canonical documentation is on :doc:`vibrations` and :doc:`phonons`.
For units, geometry conventions and supported backends, start with :doc:`../../guide/compute`.

.. contents:: On this page
   :local:
   :depth: 1

.. currentmodule:: turbomace

Load and evaluate a model
-------------------------

.. autofunction:: load

.. autoclass:: TurboMACE

Combine models and corrections
------------------------------

.. autoclass:: SumModel
   :members: compute

.. autoclass:: Committee
   :members: compute

.. autoclass:: Dispersion

.. autoclass:: FourierD3

.. autoclass:: Electrostatics

GPU execution
-------------

.. autoclass:: MultiGPU

.. autofunction:: set_cuda_allocator

Graphs, programs and warnings
-----------------------------

.. autoclass:: Graph

.. autoclass:: Program

.. autofunction:: next_graph_version

.. autoexception:: TurboMACEWarning
