turbomace.committee
===================

A committee of models: the mean, each member's value and the variance; a potential for the MD and relaxation
drivers (:doc:`../../guide/compute`). For members that share everything but their readouts, :func:`mean_model`
compiles their mean into one model that evaluates the shared layers once (the mean only, without member values).

:class:`turbomace.Committee` is documented on the :doc:`turbomace` page.

.. automodule:: turbomace.committee
   :members:
   :exclude-members: Committee
   :show-inheritance:
