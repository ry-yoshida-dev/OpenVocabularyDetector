from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from .results import Results

class Model(torch.nn.Module):
    task: str
    model: torch.nn.Module | str | None

    def predict(
        self,
        source: Sequence[NDArray[np.uint8]],
        *,
        conf: float,
        iou: float,
        device: str,
        quantize: int | None,
        agnostic_nms: bool,
        verbose: bool,
    ) -> list[Results] | list[torch.Tensor]: ...
