turbomace
=========

The names most scripts need are importable from the top-level package: ``import turbomace as tm`` and then
``tm.load(...)``, ``tm.MultiGPU``, ``tm.Dispersion``. They are documented here; the other members of their
modules are on the module pages.

``tm.Vibrations`` / ``tm.Phonons`` and their result/statistics classes are loaded lazily;
their canonical documentation is on :doc:`vibrations` and :doc:`phonons`.
For units, geometry conventions and supported backends, start with :doc:`../../guide/compute`.

.. currentmodule:: turbomace

.. autofunction:: load

.. autoclass:: TurboMACE
   :members:

.. autoclass:: Graph
   :members:

.. autoclass:: Program
   :members:

.. autoclass:: MultiGPU
   :members:

.. autoclass:: Dispersion
   :members:

.. autoclass:: FourierD3
   :members:

.. autoclass:: SumModel
   :members: compute

.. autoclass:: Committee
   :members: compute

.. autoclass:: Electrostatics
   :members: compute

.. autofunction:: set_cuda_allocator

.. autoexception:: TurboMACEWarning

.. autofunction:: next_graph_version
