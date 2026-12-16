C++ API
=======

Generated from the ``//!`` doc-comments in ``source/soillib`` via Doxygen and
Breathe, one section per header, grouped the way the source tree already is
rather than by C++ namespace -- everything lives in ``soil``, so the
namespace carves nothing up, while the directory layout is the real
organising structure. Internal helpers (``detail`` namespaces) are excluded
throughout. Vendored third-party dependencies (FastNoiseLite, and silt's own
dependencies) live as git submodules under ``ext/`` and are not part of
soillib's own source tree, so they never enter this reference at all.

I/O
---

Image import/export, including floating-point TIFF and native
GeoTIFF with GDAL metadata extensions.

.. doxygenfile:: tiff.hpp

.. doxygenfile:: geotiff.hpp

Model
-----

The simulation models themselves, one subdirectory per family.

Creep
~~~~~

Nonlinear hillslope creep: the divergence of a downhill sediment flux over
the D8 links, with a critical-slope cutoff on the flux law.

.. doxygenfile:: creep.hpp

Filter
~~~~~~

.. doxygenfile:: gaussian.hpp

Gradient
~~~~~~~~

.. doxygenfile:: grad.hpp

Graph
~~~~~

Flow-graph construction and accumulation over it.

.. doxygenfile:: graph.hpp

Path
~~~~

Particle-based transport: erosion models, path integration and sampling.

.. doxygenfile:: erosion.hpp

.. doxygenfile:: path.hpp

.. doxygenfile:: sample.hpp

SPL
~~~

Detachment-limited stream-power-law incision, and its application to a
height field.

.. doxygenfile:: spl.hpp

Operations
----------

Standalone kernelized operations over tensors.

.. doxygenfile:: cone.hpp

.. doxygenfile:: fractal.hpp

.. doxygenfile:: noise.hpp

.. doxygenfile:: normal.hpp

.. doxygenfile:: resize.hpp

Utility
-------

.. doxygenfile:: timer.hpp

.. doxygenfile:: yield.hpp
