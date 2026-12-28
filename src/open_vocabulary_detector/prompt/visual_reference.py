from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, FloatArray
from geometry import Box2DFormat, Boxes2D
from PIL import Image


@dataclass(frozen=True, eq=False)
class VisualReference:
    """
    Reference image with boxes showing instances of one prompt class.

    References compare by identity, so a prompt reusing the same reference objects reuses its cached encoding. The image
    and the boxes are copied, so a query stays the same when the originals change, such as a reused frame buffer.

    Attributes
    ----------
    image : Image.Image
        Reference image.
    boxes : Boxes2D[FloatArray]
        Boxes around the shown instances in absolute XYXY pixel coordinates, shape (N, 4).

    Raises
    ------
    ValueError
        If there is no box, boxes are not XYXY, or a box is not finite, has no area or lies outside the image.
    """

    image: Image.Image
    boxes: Boxes2D[FloatArray]

    def __post_init__(self) -> None:
        if len(self.boxes) == 0:
            raise ValueError("a visual reference needs at least one box.")
        if self.boxes.box_format is not Box2DFormat.XYXY:
            raise ValueError(f"boxes must be in XYXY format. got {self.boxes.box_format}")
        object.__setattr__(self, "boxes", Boxes2D(self.xyxy, Box2DFormat.XYXY))
        width, height = self.image.size
        xyxy: Float64Array = self.xyxy
        if not bool(self.boxes.is_valid().all()):
            raise ValueError(f"boxes must be finite with x1 < x2 and y1 < y2. got {xyxy.tolist()}")
        if bool(((xyxy[:, :2] < 0).any()) or (xyxy[:, 2] > width).any() or (xyxy[:, 3] > height).any()):
            raise ValueError(f"boxes must lie inside the {width}x{height} image. got {xyxy.tolist()}")
        object.__setattr__(self, "image", self.image.copy())

    @property
    def xyxy(self) -> Float64Array:
        """
        Copy of the boxes as a plain array.

        Returns
        -------
        Float64Array
            Absolute XYXY pixel boxes, shape (N, 4).
        """
        return np.array(self.boxes.value, dtype=np.float64).reshape(-1, 4)

    @property
    def normalized_xyxy(self) -> Float64Array:
        """
        Boxes relative to the image size.

        Returns
        -------
        Float64Array
            XYXY boxes in ``[0, 1]``, shape (N, 4).
        """
        width, height = self.image.size
        return self.xyxy / np.array([width, height, width, height], dtype=np.float64)
