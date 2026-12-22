from typing import Literal

from pydantic import BaseModel, Field


class Jacobi(BaseModel, extra="forbid"):
    type: Literal["Jacobi"]
    max_block_size: int = Field(1, ge=1, le=32)


class PgmCoarsening(BaseModel, extra="forbid"):
    max_iterations: int = Field(15, ge=1, le=2**31 - 1)
    max_unassigned_ratio: float = Field(0.05, ge=0, le=1)
    deterministic: bool = True
    skip_sorting: bool = False


class Multigrid(BaseModel, extra="forbid"):
    type: Literal["Multigrid"]
    nCellsInCoarsestLevel: int = Field(64, ge=1, le=2**31 - 1)
    max_levels: int = Field(10, ge=1, le=2**31 - 1)
    cycle: Literal["v", "w", "f"] = "v"
    smoother_iters: int = Field(1, ge=1, le=2**31 - 1)
    smoother_relax: float = Field(0.9, gt=0, lt=2)
    coarsening: PgmCoarsening = Field(default_factory=PgmCoarsening)
