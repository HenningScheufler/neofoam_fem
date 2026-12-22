"""Serial thermal solve. Report relative residual, median ms and five samples after two warmups."""

from time import perf_counter

import numpy as np
from petsc4py import PETSc

from neofoam_fem.linear_solvers import GinkgoSettings, PetscSettings
from neofoam_fem.linear_solvers.ginkgo.fem import GinkgoPC
from neofoam_fem.linear_solvers.petsc.fem import LU
from neofoam_fem.solid.configs import SolidCase
from neofoam_fem.solid.region import SolidRegion

if PETSc.COMM_WORLD.size != 1:
    raise RuntimeError("Run on one MPI rank")
case = SolidCase.model_validate(
    dict(
        mesh=dict(type="rectangle", lengths=[1.0, 1.0], cells=[64, 64]),
        thermal=dict(
            patches={
                "xmin": dict(type="fixedTemperature", T=300),
                "xmax": dict(type="fixedTemperature", T=400),
            }
        ),
    )
)
r = SolidRegion(case)
r.solve()
p = r.thermal._problem
A, b = p.A, p.b
x = b.duplicate()
res = b.duplicate()
print(A.size, A.getInfo()["nz_used"], A.comm.size)
for method, pc in [
    ("cg", "jacobi"),
    ("cg", "none"),
    ("gmres", "jacobi"),
    ("bicgstab", "jacobi"),
    ("cg", "multigrid"),
    ("gmres", "multigrid"),
]:
    for backend in ("petsc", "ginkgo"):
        times = []
        g = backend == "ginkgo"
        settings = (GinkgoSettings if g else PetscSettings)(
            backend=backend,
            solver=method if g or method != "bicgstab" else "bcgs",
            preconditioner=pc if g or pc != "multigrid" else "gamg",
            rtol=1e-8,
        )
        for i in range(7):
            x.set(0)
            start = perf_counter()
            k = PETSc.KSP().create(A.comm)
            k.setOperators(A)
            k.setErrorIfNotConverged(True)
            if g:
                k.setType("preonly")
                k.pc.setType("python")
                k.pc.setPythonContext(GinkgoPC(settings, A.comm.tompi4py()))
            else:
                opts = settings.options(LU)
                k.setType(opts["ksp_type"])
                k.pc.setType(opts["pc_type"])
                k.setTolerances(rtol=settings.rtol, max_it=settings.max_iterations)
                k.setPCSide(PETSc.PC.Side.RIGHT if method != "cg" else PETSc.PC.Side.LEFT)
                k.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
            k.solve(b, x)
            A.mult(x, res)
            res.axpy(-1, b)
            err = res.norm() / b.norm()
            times.append((perf_counter() - start) * 1000)
            k.destroy()
            if not err <= settings.rtol:
                raise RuntimeError(f"{backend} {method} {pc}: relative residual {err}")
        print(backend, method, pc, err, np.median(times[2:]), times[2:], flush=True)
