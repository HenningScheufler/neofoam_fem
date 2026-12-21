# Thermoelastic plate

The thermal region solves steady conduction across an aluminium plate with its
edges held at 293.15 K and 353.15 K. The elastic region receives the cell
temperatures and computes the resulting thermal expansion with the left edge
clamped. Both regions cover the same plate and use the same mesh geometry.

With NeoFOAM and the FEM plugin installed, run this from the repository root.

```bash
neofoam-fem multirun -case examples/thermoelastic_plate
```
