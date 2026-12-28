import numpy as np
import torch
from numpy.typing import NDArray

class Boxes:
    @property
    def xyxy(self) -> torch.Tensor | NDArray[np.float32]: ...
    @property
    def conf(self) -> torch.Tensor | NDArray[np.float32]: ...
    @property
    def cls(self) -> torch.Tensor | NDArray[np.float32]: ...

class Results:
    boxes: Boxes | None

    def __init__(
        self, orig_img: NDArray[np.uint8], path: str, names: dict[int, str], boxes: torch.Tensor | None = None
    ) -> None: ...
