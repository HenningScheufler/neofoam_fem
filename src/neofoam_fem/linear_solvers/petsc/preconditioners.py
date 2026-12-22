from typing import Literal

from pydantic import BaseModel, Field

from neofoam_fem.linear_solvers.base import PetscOptions


class Gamg(BaseModel, extra="forbid"):
    type: Literal["GAMG"]
    coarse_eq_limit: int | None = Field(None, ge=1)
    threshold: float | None = Field(None, ge=0, lt=1)
    agg_nsmooths: int | None = Field(None, ge=0)

    def options(self) -> PetscOptions:
        return {
            key: value
            for key, value in {
                "pc_gamg_coarse_eq_limit": self.coarse_eq_limit,
                "pc_gamg_threshold": self.threshold,
                "pc_gamg_agg_nsmooths": self.agg_nsmooths,
            }.items()
            if value is not None
        }
