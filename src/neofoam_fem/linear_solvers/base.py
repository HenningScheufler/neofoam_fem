from pydantic import BaseModel, ConfigDict, Field

PetscOptions = dict[str, str | int | float | bool]


class IterationControls(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rtol: float = Field(1e-10, gt=0, lt=1)
    max_iterations: int = Field(2000, gt=0, le=2**31 - 1)
