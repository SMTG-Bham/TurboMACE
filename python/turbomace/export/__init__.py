"""Export of mace-torch models into TurboMACE op programs (``.tmace`` files).

:func:`export_model` converts a loaded mace-torch model into a :class:`~turbomace.program.Program`, which
:meth:`~turbomace.program.Program.save` writes and :func:`turbomace.load` reads; the ``turbomace-export``
command (:func:`turbomace.export.cli.main`) does both for a model file. Export needs torch and mace-torch,
which are imported only when one of these names is first used, so ``import turbomace.export`` stays cheap
and the command can set ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD`` before torch is imported.
"""

__all__ = ["Exporter", "UnsupportedModelError", "export_model", "export_model_file",
           "factor_symcon", "merge_symcon", "restrict_elements", "single_element"]


def __getattr__(name):
    if name == "restrict_elements":
        from ._single_element import restrict_elements

        return restrict_elements
    if name == "single_element":
        from ._single_element import single_element

        return single_element
    if name == "factor_symcon":
        from ._moments import factor_symcon

        return factor_symcon
    if name == "merge_symcon":
        from ._symcon import merge_symcon

        return merge_symcon
    if name == "export_model_file":
        from .checkpoint import export_model_file

        return export_model_file
    if name in __all__:
        from . import mace_export

        return getattr(mace_export, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
