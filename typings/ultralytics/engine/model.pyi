from collections.abc import Sequence

import torch
from PIL import Image

from .results import Results

class Model(torch.nn.Module):
    task: str
    model: torch.nn.Module | str | None

    def predict(
        self,
        source: Sequence[Image.Image],
        *,
        conf: float,
        iou: float,
        device: str,
        quantize: int | None,
        agnostic_nms: bool,
        verbose: bool,
    ) -> list[Results] | list[torch.Tensor]: ...
