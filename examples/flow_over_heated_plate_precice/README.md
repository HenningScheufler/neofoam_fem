# Flow over a heated plate through preCICE: NeoFOAM fluid and fenicsxSolid as two participants

[../flow_over_heated_plate](../flow_over_heated_plate) with preCICE in place of NeoFOAM's
native coupling loop. Each side runs as a preCICE participant in a process of its own. Each
participant is a multiRun case with a single region:

| participant | case | region | coupled patch |
|---|---|---|---|
| `Fluid` | `fluid-neofoam/` | `fluid`: NeoFOAM `incompressibleFluid` (OpenFOAM via pybFoam) | `interface` (`coupledTemperature`, Dirichlet: reads `T`, writes `q`) |
| `Solid` | `solid-fenicsx/` | `solid`: `fenicsxSolid` (dolfinx, P2) | `ymax` (`coupledHeatFlux`, Neumann: reads `q`, writes `T`) |

The region files are the native case's, unchanged. The only differences are:

* `system/controlDict.yaml`, which lists a single region;
* `system/coupling.yaml`, which holds a single coupling of `type: precice`:
  ```yaml
  couplings:
    - type: precice
      region: fluid
      participant: Fluid
      config: ../precice-config.xml
      meshes: {interface: Fluid-Mesh}      # port -> preCICE mesh (its face centres / dofs)
      wraps:
        fluid: {operations: [inner_loop]}
  ```
* `precice-config.xml`, modelled on preCICE's flow-over-heated-plate tutorial, with:
  * serial-implicit coupling, the fluid first;
  * a nearest-neighbour mapping on the reading side;
  * Aitken (initial relaxation 0.1) on `T`;
  * relative convergence of `T` and `q` to 1e-5 within 30 iterations;
  * the plate's 310 K as the initial `T`.

  The preCICE data names are the `@coupled` field names, `T` and `q`. The sides are swapped
  relative to preCICE's tutorial, where the fluid writes the temperature. Here they follow the
  native case: `q` is the heat flux into the fluid, as in the native exchange.

```sh
PYTHONPATH=... ./Allrun   # ~95 s; needs neofoam with the preCICE coupling and pyprecice (pixi run install-precice)
./Allclean
```

Result at t = 1 s, from `log.compare`. The native case must have been run first (its `./Allrun`):

| | preCICE | native (NeoFOAM loop) | native, heatConductionNeoN | preCICE tutorial |
|---|---|---|---|---|
| mean fluid wall temperature | 303.729 K | 303.729 K | 303.751 K | 303.77 K |
| mean plate top temperature | 303.857 K | 303.857 K | 303.869 K | |
| plate top, preCICE − native | max 4e-6 K | | | |
| fluid passes per time step | 9.74 (at most 14) | 12.44 (including the final pass) | | |
| runtime | 95 s (both participants) | 119 s (`./Allrun`) | | |

All 100 windows converge. Both runs are serial with `OMP_NUM_THREADS=1`, under a 6 GB cap.
