"""The solid case: material, physics settings, mesh and boundary conditions, and its results.

A case can be written as YAML/JSON and validated with ``SolidCase.model_validate(...)``. Units
are SI throughout; temperatures are in kelvin.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, field_serializer, model_validator

from neofoam_fem.fields.bc import HeatFlux, MechanicalBC, ThermalBC
from neofoam_fem.io.base import Io, Var, Vec
from neofoam_fem.mesh.configs import Interval, MeshSpec

__all__ = [
    "ALUMINIUM",
    "Contact",
    "Density",
    "Material",
    "MechanicalSettings",
    "SolidCase",
    "SolidResult",
    "ThermalSettings",
]


class Material(Io):
    """Isotropic linear thermoelastic solid; the defaults are aluminium 6061-T6."""

    E: float = Var(68.9e9, 1e6, 1e13, "Pa", "Young's modulus")
    nu: float = Var(0.33, 0.0, 0.499, "-", "Poisson's ratio")
    alpha: float = Var(23.6e-6, 0.0, 1e-3, "1/K", "linear thermal expansion coefficient")
    k: float = Var(167.0, 1e-3, 1e4, "W/(m K)", "thermal conductivity")
    rho: float = Var(2700.0, 1.0, 3e4, "kg/m^3", "density")
    cp: float = Var(896.0, 1.0, 1e5, "J/(kg K)", "specific heat capacity")


ALUMINIUM = Material()


class ThermalSettings(Io):
    """Heat conduction ``rho cp dT/dt = div(k grad T) + Q`` (backward Euler), or steady.

    ``end_time``/``dt`` drive a standalone transient run; in a coupled NeoFOAM case the
    shared time loop gives the step instead."""

    patches: dict[str, ThermalBC] = Field(default_factory=dict)
    source: float = Var(0.0, -1e12, 1e12, "W/m^3", "volumetric heat source")
    transient: bool = False
    T_init: float = Var(293.15, 0.0, 5000.0, "K", "initial temperature")
    end_time: float = Var(1.0, 0.0, 1e9, "s", "end time of a standalone transient run")
    dt: float = Var(1.0, 1e-9, 1e9, "s", "time step of a standalone transient run")
    degree: int = Field(1, ge=1, le=3)

    family: Literal["Lagrange"] = "Lagrange"
    petsc_options: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_transient(self) -> "ThermalSettings":
        for name, bc in self.patches.items():
            if isinstance(bc, HeatFlux) and bc.factor is not None and not self.transient:
                raise ValueError(f"patch {name!r}: a factor over time needs transient: true")
        return self


class Contact(Io):
    """Contact of the ``slave`` patch on the ``master`` patch (small sliding).

    ``method: penalty`` (default) uses an active set: a slave node is in contact where its gap to
    the master surface closes; the penalty stiffness is ``penalty * E / h`` per area (``E`` the
    largest Young's modulus of the case, ``h`` the size of the master facet). Slave nodes farther
    than ``search_distance`` from the master surface, or beside it, are never in contact.

    ``method: nitsche`` integrates the contact pressure over both patches (dolfinx_contact).

    ``method: flexibility`` reduces the problem to the contact nodes by their compliance matrix:
    no parameter and no penetration, but a direct solver and one solve per contact node."""

    slave: str
    master: str
    penalty: float = Var(10.0, 1e-3, 1e6, "-", "penalty stiffness in units of E/h")
    search_distance: float = Var(1e-3, 0.0, 1e3, "m", "largest initial gap that can close")
    #: ``penalty``: node-to-surface penalty with an active set (built in, frictionless);
    #: ``nitsche``: unbiased Nitsche from the optional package dolfinx_contact (consistent,
    #: so far less penetration; optional Coulomb friction);
    #: ``flexibility``: compliance matrix of the contact nodes (built in, frictionless, serial).
    #: All pairs of a case use one method.
    method: Literal["penalty", "nitsche", "flexibility"] = "penalty"
    nitsche_gamma: float = Var(10.0, 1e-3, 1e6, "-", "Nitsche stabilisation in units of E/h")
    friction: float = Var(0.0, 0.0, 10.0, "-", "Coulomb friction coefficient (nitsche only)")


class Density(Io):
    """A material density per cell, the variable of a topology optimisation
    (:mod:`neofoam_fem.solid.density`). The stiffness is the material's times
    ``min_stiffness + (1 - min_stiffness) * filtered^penalty``, the weight that times ``filtered``.

    ``file`` is a NumPy ``.npy`` array with one value in [0, 1] per cell; a relative path starts
    at the case folder. The order of the cells is

    * ``gmsh``: that of the mesh file (``gmsh.model.mesh.getElements(gdim)``);
    * ``rectangle`` of quadrilaterals: along y first, cell ``(i, j)`` is ``i * cells[1] + j``;
    * ``box`` of hexahedra: along x first, ``(i, j, k)`` is ``i + cells[0] * (j + cells[1] * k)``;
    * triangles and tetrahedra: the order in which dolfinx creates them."""

    file: Path
    penalty: float = Var(3.0, 1.0, 10.0, "-", "SIMP power: above 1, it makes half density poor")
    min_stiffness: float = Var(1e-9, 1e-12, 1.0, "-", "relative stiffness of an empty cell")
    filter_radius: float = Var(0.0, 0.0, 1e6, "m", "radius of the density filter, 0: none")

    @field_serializer("file")
    def _file_as_text(self, file: Path) -> str:
        return str(file)


class MechanicalSettings(Io):
    """Linear (thermo)elasticity, small strain. 2D meshes are plane strain or plane stress.

    Quasi-static by default; ``dynamic`` adds inertia (generalized-alpha, as NeoFOAM's
    ``linearElasticity``), with the step from the coupled time loop or ``dt``/``end_time``."""

    patches: dict[str, MechanicalBC] = Field(default_factory=dict)
    dynamic: bool = False
    end_time: float = Var(1.0, 0.0, 1e9, "s", "end time of a standalone dynamic run")
    dt: float = Var(1e-3, 1e-12, 1e9, "s", "time step of a standalone dynamic run")
    T_ref: float = Var(293.15, 0.0, 5000.0, "K", "stress-free temperature")
    thermal_strain: bool = True
    plane: Literal["strain", "stress"] = "strain"
    gravity: tuple[float, ...] = Vec((0.0, 0.0, 0.0), "m/s^2", "body acceleration")
    degree: int = Field(1, ge=1, le=3)
    #: ``direct``: LU (MUMPS); ``iterative``: CG with smoothed-aggregation AMG (GAMG) and the
    #: rigid body modes as near-null space, for large 3D meshes (much less memory than LU)
    linear_solver: Literal["direct", "iterative"] = "direct"
    #: contact pairs between patches, solved by active-set iterations (quasi-static only)
    contact: list[Contact] = Field(default_factory=list)
    contact_iterations: int = Field(50, ge=1, le=1000)
    #: a density per cell, for topology optimisation
    density: Optional[Density] = None

    family: Literal["Lagrange"] = "Lagrange"
    petsc_options: dict[str, str | int | float | bool] = Field(default_factory=dict)
    density_petsc_options: dict[str, str | int | float | bool] = Field(default_factory=dict)
    initial_displacement: tuple[float, ...] = (0.0, 0.0, 0.0)
    alpha_m: float = Field(0.2, ge=0, lt=1)
    alpha_f: float = Field(0.4, ge=0, lt=1)

    @model_validator(mode="after")
    def _check_contact(self) -> "MechanicalSettings":
        if self.contact and self.dynamic:
            raise ValueError("contact is quasi-static only")
        if self.contact and self.density:
            raise ValueError("contact does not support a density per cell")
        if len({c.method for c in self.contact}) > 1:
            raise ValueError("all contact pairs of a case must use the same method")
        if any(c.friction > 0 and c.method != "nitsche" for c in self.contact):
            raise ValueError("friction needs contact method 'nitsche'")
        return self


class SolidCase(Io):
    """A solid region: mesh, material, and optional thermal and mechanical problems.

    With both, the thermal solution drives the thermal strain of the mechanical problem
    (one-way thermo-mechanical coupling)."""

    mesh: MeshSpec
    material: Material = ALUMINIUM
    #: materials of named bodies (volume physical groups of a gmsh mesh); other cells: ``material``
    materials: dict[str, Material] = Field(default_factory=dict)
    thermal: Optional[ThermalSettings] = None
    mechanical: Optional[MechanicalSettings] = None

    @model_validator(mode="after")
    def _check(self) -> "SolidCase":
        if self.thermal is None and self.mechanical is None:
            raise ValueError("a solid case needs a thermal and/or a mechanical problem")
        if self.mechanical is not None and isinstance(self.mesh, Interval):
            raise ValueError("elasticity needs a 2D or 3D mesh")
        return self


class SolidResult(Io):
    """Scalar results of a solid solve (absent physics give NaN-free defaults of 0)."""

    T_max: float = Var(0.0, unit="K", doc="maximum temperature")
    T_min: float = Var(0.0, unit="K", doc="minimum temperature")
    T_mean: float = Var(0.0, unit="K", doc="volume-averaged temperature")
    Q_in: float = Var(0.0, unit="W", doc="net heat flow into the solid through its boundary")
    u_max: float = Var(0.0, 0.0, unit="m", doc="maximum displacement magnitude")
    von_mises_max: float = Var(0.0, 0.0, unit="Pa", doc="maximum von Mises stress")
    volume: float = Var(0.0, 0.0, unit="m^3", doc="solid volume (area in 2D)")
