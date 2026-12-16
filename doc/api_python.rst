Python API
==========

Generated from the built extension module and from ``python/soillib``.
Docstrings on the C++-backed names come from nanobind's ``.def(...)``
bindings, or from its auto-generated signature where none is given.

.. automodule:: soillib
   :members:
   :undoc-members:
   :imported-members:
   :show-inheritance:

Flow Routing
------------

Convenience compositions over the receiver-graph and accumulation kernels,
pure Python. Also reachable as ``soillib.flow.*``.

.. automodule:: soillib.flow
   :members:
   :undoc-members:

Erosion Model
-------------

Tensor bookkeeping and step choreography over the individual transport and
mass-transfer kernels, pure Python. Also reachable as ``soillib.erosion.*``.

.. automodule:: soillib.erosion
   :members:
   :undoc-members:

Stream Power
------------

Stream-power erosion composed from the per-cell SPL, gradient and
flow-routing primitives, pure Python. Also reachable as ``soillib.spl.*``.

.. automodule:: soillib.spl
   :members:
   :undoc-members:

Utilities
---------

Plotting and file-iteration helpers, pure Python. Also reachable as
``soillib.util.*``.

.. automodule:: soillib.util
   :members:
   :undoc-members:
