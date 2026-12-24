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
