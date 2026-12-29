from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, FloatArray, Int64Array
from geometry import Box2D, Box2DFormat, Boxes2D
from image_tools import ImageSize

from ..prompt import Prompt
from .detection import Detection


@dataclass(frozen=True, eq=False)
class DetectionResult:
    """
    Model-independent detections for one image.

    Each detection keeps the prompt query that matched it; its class is the class of that query,
    so several queries (e.g. ``"suv"``, ``"taxi"`` and a van reference image) report the same class (``"car"``).

    Attributes
    ----------
    boxes : Boxes2D[FloatArray]
        Bounding boxes in absolute XYXY pixel coordinates, shape (N, 4).
    confidences : Float64Array
        Confidence of each detection in ``[0, 1]``, shape (N,).
    query_ids : Int64Array
        Matched query of each detection, indexing ``prompt.queries``, shape (N,).
    prompt : Prompt
        Prompt whose queries were scored.
    image_size : ImageSize
        Size of the image the boxes refer to.

    Raises
    ------
    ValueError
        If array lengths disagree, boxes are not XYXY, a coordinate is NaN, a confidence is NaN or outside ``[0, 1]``,
        or a query id is out of range.
    """

    boxes: Boxes2D[FloatArray]
    confidences: Float64Array
    query_ids: Int64Array
    prompt: Prompt
    image_size: ImageSize

    def __post_init__(self) -> None:
        if self.boxes.box_format is not Box2DFormat.XYXY:
            raise ValueError(f"boxes must be in XYXY format. got {self.boxes.box_format}")
        if bool(np.isnan(self.boxes.value).any()):
            raise ValueError(f"box coordinates must not be NaN. got {self.boxes.value.tolist()}")
        detection_count: int = len(self.boxes)
        if self.confidences.shape != (detection_count,):
            raise ValueError(f"confidences must have shape ({detection_count},). got {self.confidences.shape}")
        if self.query_ids.shape != (detection_count,):
            raise ValueError(f"query_ids must have shape ({detection_count},). got {self.query_ids.shape}")
        if not bool(((self.confidences >= 0.0) & (self.confidences <= 1.0)).all()):
            raise ValueError(f"confidences must be in [0, 1]. got {self.confidences}")
        query_count: int = len(self.prompt.queries)
        if detection_count and (self.query_ids.min() < 0 or self.query_ids.max() >= query_count):
            raise ValueError(f"query_ids must be in [0, {query_count}). got {self.query_ids}")

    @classmethod
    def from_xyxy(
        cls,
        xyxy: Float64Array,
        confidences: Float64Array,
        query_ids: Int64Array,
        prompt: Prompt,
        image_size: ImageSize,
    ) -> "DetectionResult":
        """
        Build a result from raw XYXY pixel boxes.

        Boxes are clipped to the image, and boxes with zero width or height
        after clipping are dropped together with their confidences and query ids.

        Parameters
        ----------
        xyxy : Float64Array
            Absolute pixel boxes, shape (N, 4).
        confidences : Float64Array
            Confidence of each detection in ``[0, 1]``, shape (N,).
        query_ids : Int64Array
            Matched query of each detection, indexing ``prompt.queries``, shape (N,).
        prompt : Prompt
            Prompt whose queries were scored.
        image_size : ImageSize
            Size of the source image.

        Raises
        ------
        ValueError
            If the arrays do not have these shapes, or a coordinate is NaN.

        Returns
        -------
        DetectionResult
            Sanitized detections.
        """
        if xyxy.shape != (len(confidences), 4) or len(query_ids) != len(confidences):
            raise ValueError(
                "xyxy, confidences and query_ids must have shapes (N, 4), (N,) and (N,). "
                + f"got {xyxy.shape}, {confidences.shape} and {query_ids.shape}"
            )
        if bool(np.isnan(xyxy).any()):
            raise ValueError(f"box coordinates must not be NaN. got {xyxy.tolist()}")
        boxes: Boxes2D[Float64Array] = Boxes2D(np.asarray(xyxy, dtype=np.float64), Box2DFormat.XYXY).clipped(
            image_size.width, image_size.height
        )
        is_valid: BoolArray = boxes.is_valid()
        return cls(
            boxes=boxes[is_valid],
            confidences=np.asarray(confidences, dtype=np.float64)[is_valid],
            query_ids=np.asarray(query_ids, dtype=np.int64)[is_valid],
            prompt=prompt,
            image_size=image_size,
        )

    @classmethod
    def from_normalized_cxcywh(
        cls,
        normalized_cxcywh: Float64Array,
        confidences: Float64Array,
        query_ids: Int64Array,
        prompt: Prompt,
        image_size: ImageSize,
    ) -> "DetectionResult":
        """
        Build a result from center-size boxes normalized to ``[0, 1]``.

        Parameters
        ----------
        normalized_cxcywh : Float64Array
            Boxes as (cx, cy, w, h) relative to the image size, shape (N, 4).
        confidences : Float64Array
            Confidence of each detection in ``[0, 1]``, shape (N,).
        query_ids : Int64Array
            Matched query of each detection, indexing ``prompt.queries``, shape (N,).
        prompt : Prompt
            Prompt whose queries were scored.
        image_size : ImageSize
            Size of the source image.

        Returns
        -------
        DetectionResult
            Detections in absolute XYXY pixel coordinates.
        """
        scale: Float64Array = np.array(
            [image_size.width, image_size.height, image_size.width, image_size.height], dtype=np.float64
        )
        absolute_cxcywh: Float64Array = np.asarray(normalized_cxcywh, dtype=np.float64) * scale
        return cls.from_xyxy(
            xyxy=Boxes2D(absolute_cxcywh, Box2DFormat.CXCYWH).to_format(Box2DFormat.XYXY),
            confidences=confidences,
            query_ids=query_ids,
            prompt=prompt,
            image_size=image_size,
        )

    @classmethod
    def empty(cls, prompt: Prompt, image_size: ImageSize) -> "DetectionResult":
        """
        Build a result without detections.

        Parameters
        ----------
        prompt : Prompt
            Prompt whose queries were scored.
        image_size : ImageSize
            Size of the source image.

        Returns
        -------
        DetectionResult
            Result with zero detections.
        """
        return cls.from_xyxy(
            xyxy=np.zeros((0, 4), dtype=np.float64),
            confidences=np.zeros((0,), dtype=np.float64),
            query_ids=np.zeros((0,), dtype=np.int64),
            prompt=prompt,
            image_size=image_size,
        )

    @property
    def xyxy(self) -> Float64Array:
        """
        Copy of the boxes as a plain array.

        Returns
        -------
        Float64Array
            Absolute XYXY pixel boxes, shape (N, 4).
        """
        return np.array(self.boxes.value, dtype=np.float64)

    @property
    def class_names(self) -> tuple[str, ...]:
        """
        Output class names of the prompt.

        Returns
        -------
        tuple[str, ...]
            Names in class-id order.
        """
        return self.prompt.class_names

    @property
    def class_ids(self) -> Int64Array:
        """
        Output class of each detection, i.e. the class of its matched query.

        Returns
        -------
        Int64Array
            Indices into ``class_names``, shape (N,).
        """
        return self.prompt.class_ids_of(self.query_ids)

    def __len__(self) -> int:
        return len(self.boxes)

    def __iter__(self) -> Iterator[Detection]:
        xyxy: Float64Array = self.xyxy
        for index in range(len(self)):
            query_id: int = int(self.query_ids[index])
            class_id: int = self.prompt.query_class_ids[query_id]
            yield Detection(
                box=Box2D.register(value=xyxy[index], box2d_format=Box2DFormat.XYXY),
                confidence=float(self.confidences[index]),
                class_id=class_id,
                class_name=self.class_names[class_id],
                matched_query=self.prompt.queries[query_id],
            )

    def select(self, indices: BoolArray | Int64Array) -> "DetectionResult":
        """
        Keep a subset of detections.

        Parameters
        ----------
        indices : BoolArray | Int64Array
            Boolean mask of shape (N,) or integer indices.

        Raises
        ------
        IndexError
            If the mask has another shape, or an index is negative or not below N.

        Returns
        -------
        DetectionResult
            Detections at the given indices, in the given order.
        """
        if indices.dtype != np.bool_ and bool((indices < 0).any()):
            raise IndexError(f"indices must not be negative. got {indices}")
        return DetectionResult(
            boxes=Boxes2D.register(value=self.xyxy[indices].reshape(-1, 4), box2d_format=Box2DFormat.XYXY),
            confidences=self.confidences[indices],
            query_ids=self.query_ids[indices],
            prompt=self.prompt,
            image_size=self.image_size,
        )

    def filter_by_confidence(self, confidence_threshold: float) -> "DetectionResult":
        """
        Keep detections whose confidence is at least ``confidence_threshold``.

        Parameters
        ----------
        confidence_threshold : float
            Minimum confidence to keep.

        Returns
        -------
        DetectionResult
            Filtered detections.
        """
        return self.select(self.confidences >= confidence_threshold)

    def sort_by_confidence(self) -> "DetectionResult":
        """
        Order detections by descending confidence.

        Returns
        -------
        DetectionResult
            Sorted detections.
        """
        order: Int64Array = np.argsort(-self.confidences, kind="stable").astype(np.int64)
        return self.select(order)

    def non_maximum_suppression(self, iou_threshold: float, is_class_agnostic: bool = False) -> "DetectionResult":
        """
        Remove overlapping detections, keeping the most confident box.

        Parameters
        ----------
        iou_threshold : float
            Boxes overlapping a kept box with IoU above this value are removed.
        is_class_agnostic : bool, optional
            If True, suppress across classes; otherwise only within each class, so boxes matched by different
            queries of one class suppress each other.

        Raises
        ------
        ValueError
            If ``iou_threshold`` is outside ``[0, 1]``.

        Returns
        -------
        DetectionResult
            Kept detections ordered by descending confidence.
        """
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in [0, 1]. got {iou_threshold}")
        if not len(self):
            return self
        # Imported here because it loads PyTorch, which importing this package does not need.
        import torch
        from torchvision.ops import batched_nms

        order: Int64Array = np.argsort(-self.confidences, kind="stable").astype(np.int64)
        group_ids: Int64Array = np.zeros_like(self.query_ids) if is_class_agnostic else self.class_ids
        xyxy: Float64Array = self.xyxy[order]
        # torchvision moves the groups apart by the largest coordinate, which only separates boxes without negative ones.
        kept: torch.Tensor = batched_nms(
            torch.from_numpy(xyxy - xyxy.min(initial=0.0)),
            torch.from_numpy(self.confidences[order].astype(np.float64)),
            torch.from_numpy(group_ids[order]),
            iou_threshold,
        )
        # Sorted again because torchvision does not keep the order of equally confident boxes.
        return self.select(order[np.sort(kept.numpy())])

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(detections={len(self)}, "
            + f"image_size=({self.image_size.width}, {self.image_size.height}), "
            + f"class_names={self.class_names})"
        )
