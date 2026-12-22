"""PETSc options and the near-null space of the finite element problems."""

from typing import Any

from dolfinx import fem

from neofoam_fem.linear_solvers.base import PetscOptions

LU: PetscOptions = {
    "ksp_type": "preonly",
    "pc_type": "lu",
    "pc_factor_mat_solver_type": "mumps",
}
AMG: PetscOptions = {
    "ksp_type": "cg",
    "ksp_rtol": 1e-10,
    "ksp_max_it": 2000,
    "ksp_error_if_not_converged": True,
    "pc_type": "gamg",
    "pc_gamg_coarse_eq_limit": 1000,
    "mg_levels_ksp_type": "chebyshev",
    "mg_levels_pc_type": "jacobi",
}
# A density makes the stiffness jump by up to 1e9 between cells. The Chebyshev smoother
# then fails on many layouts. This one converges; a plain solid keeps the other, 5-12 % faster.
AMG_DENSITY = AMG | {
    "pc_gamg_threshold": 0.01,
    "mg_levels_ksp_type": "richardson",
    "mg_levels_pc_type": "sor",
}


def rigid_body_modes(V: fem.FunctionSpace) -> Any:
    """The rigid body modes of a vector space as a PETSc near-null space (for GAMG)."""
    from dolfinx import la  # noqa: PLC0415
    from petsc4py import PETSc  # noqa: PLC0415

    gdim = V.mesh.geometry.dim
    n_modes = 3 if gdim == 2 else 6
    index_map, bs = V.dofmap.index_map, V.dofmap.index_map_bs
    vecs = [la.vector(index_map, bs) for _ in range(n_modes)]
    basis = [v.array.reshape(-1, bs) for v in vecs]
    x = V.tabulate_dof_coordinates()  # one row per node (block)
    for i in range(gdim):  # translations
        basis[i][:, i] = 1.0
    if gdim == 2:
        basis[2][:, 0], basis[2][:, 1] = -x[:, 1], x[:, 0]
    else:
        basis[3][:, 0], basis[3][:, 1] = -x[:, 1], x[:, 0]
        basis[4][:, 0], basis[4][:, 2] = x[:, 2], -x[:, 0]
        basis[5][:, 2], basis[5][:, 1] = x[:, 1], -x[:, 2]
    la.orthonormalize(vecs)
    petsc_vecs = [
        PETSc.Vec().createWithArray(
            # Keep the array view so PETSc uses the existing storage.
            v.array[: bs * index_map.size_local],  # type: ignore[arg-type]
            bsize=bs,
            comm=V.mesh.comm,
        )
        for v in vecs
    ]
    return PETSc.NullSpace().create(vectors=petsc_vecs, comm=V.mesh.comm)
