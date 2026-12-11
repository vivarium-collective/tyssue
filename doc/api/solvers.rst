Solvers
=======

`QSSolver` searches for a quasi-static energy minimum; `EulerSolver` integrates the over-damped equation of motion in time and runs the events of an `EventManager` at each step. Both can relax the size of a periodic box (`QSSolver.find_energy_min(..., periodic=True)`, `EulerSolver(..., box_viscosity=...)`), see :doc:`../periodic`.

Viscous (Euler) solver
----------------------

.. automodule:: tyssue.solvers.viscous
   :members:
   :undoc-members:

Quasi-static solver
-------------------

.. automodule:: tyssue.solvers.quasistatic
   :members:
   :undoc-members:

Isotropic relaxation
--------------------

.. automodule:: tyssue.solvers.isotropic_solver
   :members:
   :undoc-members:

Legacy sheet solver
-------------------

.. automodule:: tyssue.solvers.sheet_vertex_solver
   :members:
   :undoc-members:

Base
----

.. automodule:: tyssue.solvers.base
   :members:
   :undoc-members:
