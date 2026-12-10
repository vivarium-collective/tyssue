Geometry
========

Geometry classes compute the geometrical quantities (lengths, areas, volumes, normals...) from the vertex positions. They are never instantiated: call their class methods, e.g. `SheetGeometry.update_all(sheet)`.

Base geometry
-------------

.. automodule:: tyssue.geometry.base_geometry
   :members:
   :undoc-members:

Periodic boundaries and walls
-----------------------------

Every geometry handles periodic boundaries and walls through these functions, see :doc:`../periodic`.

.. automodule:: tyssue.geometry.periodic
   :members:

Planar geometries
-----------------

.. automodule:: tyssue.geometry.planar_geometry
   :members:
   :undoc-members:

Sheet geometries
----------------

.. automodule:: tyssue.geometry.sheet_geometry
   :members:
   :undoc-members:

Bulk and monolayer geometries
-----------------------------

.. automodule:: tyssue.geometry.bulk_geometry
   :members:
   :undoc-members:

Cylinder geometry
-----------------

.. automodule:: tyssue.geometry.cylinder_geometry
   :members:
   :undoc-members:

Vessel geometry
---------------

.. automodule:: tyssue.geometry.vessel_geometry
   :members:
   :undoc-members:

Multiple sheets
---------------

.. automodule:: tyssue.geometry.multisheetgeometry
   :members:
   :undoc-members:

Utilities
---------

.. automodule:: tyssue.geometry.utils
   :members:
   :undoc-members:
