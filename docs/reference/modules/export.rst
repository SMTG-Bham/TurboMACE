turbomace.export
================

Converting mace-torch models into ``.tmace`` programs (:doc:`../../guide/export`). The names below are also
importable from ``turbomace.export``.

.. automodule:: turbomace.export.mace_export
   :members: export_model, Exporter, UnsupportedModelError
   :show-inheritance:

.. autofunction:: turbomace.export.export_model_file

.. autofunction:: turbomace.export.merge_symcon

.. autofunction:: turbomace.export.factor_symcon

.. autofunction:: turbomace.export.restrict_elements

.. autofunction:: turbomace.export.single_element

The ``turbomace-export`` command
--------------------------------

.. automodule:: turbomace.export.cli
   :members: main
