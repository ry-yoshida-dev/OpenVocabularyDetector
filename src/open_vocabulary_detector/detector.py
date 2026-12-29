from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from image_tools import ImageSize
from license_kit import LicenseExpression
from PIL import Image

from .backends import DetectorBackend
from .prompt import Prompt, PromptKind
from .results import DetectionResult
from .settings import DetectorSettings

if TYPE_CHECKING:
    import torch


@dataclass(eq=False)
class OpenVocabularyDetector(ABC):
    """
    Common base of every open-vocabulary detector, independent of the inference runtime; ``load_detector`` creates it.

    Subclasses declare the ``BACKEND`` they implement, which defines the query kinds they accept;
    a prompt using another kind is rejected before any computation. The base owns the settings,
    mini-batching and the post-processing shared by every backend (confidence threshold, optional
    class-wise NMS, sort by confidence). How the model runs (PyTorch, ONNX Runtime, TensorRT, ...)
    is up to each subclass and its runtime.

    Models score every query of the prompt, and each box keeps its best query. NMS then runs per output class,
    so boxes found by different queries of one class (``"suv"``, ``"taxi"``, a van reference image) collapse into
    the most confident one, which still records the query that matched.

    A backend that pads the images of a mini-batch to a common shape sets ``IS_BATCH_PADDED``. Padding moves its scores
    and boxes, so its mini-batches hold images of one size only, and an image gets the same detections whatever other
    images it is given with.

    Images of any mode are converted to RGB: transparent pixels are composited over white, and single-channel images of
    more than 8 bits (16-bit, 32-bit integer or float) are stretched from their lowest to their highest value.

    One detector may be called from several threads. Backends whose model holds one prompt at a time run their
    mini-batches in turn.

    Where a backend can, query embeddings are cached per text query and per visual reference,
    so prompts sharing queries or references do not recompute them.

    Attributes
    ----------
    settings : DetectorSettings
        Backend, weights, thresholds and execution.
    license : LicenseExpression
        License of the weights, with the terms of their training datasets where these are declared.

    Raises
    ------
    ValueError
        If the settings are for another backend.
    """

    BACKEND: ClassVar[DetectorBackend]
    IS_BATCH_PADDED: ClassVar[bool] = False

    settings: DetectorSettings
    license: LicenseExpression

    def __post_init__(self) -> None:
        if self.settings.backend is not self.BACKEND:
            raise ValueError(f"{type(self).__name__} needs {self.BACKEND} settings. got {self.settings.backend}")

    @property
    def supported_prompt_kinds(self) -> frozenset[PromptKind]:
        """
        Query kinds the detector accepts.

        Returns
        -------
        frozenset[PromptKind]
            Kinds supported by ``BACKEND``.
        """
        return self.BACKEND.supported_prompt_kinds

    @abstractmethod
    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        """
        Run one forward pass over at most ``settings.execution.batch_size`` RGB images.

        Parameters
        ----------
        images : Sequence[Image.Image]
            RGB images, all of one size if ``IS_BATCH_PADDED``.
        prompt : Prompt
            Classes to detect.

        Returns
        -------
        list[DetectionResult]
            One result per image, in input order.
        """

    def detect(self, image: Image.Image, prompt: Prompt) -> DetectionResult:
        """
        Detect the prompt classes in a single image.

        Parameters
        ----------
        image : Image.Image
            Input image.
        prompt : Prompt
            Classes to detect.

        Returns
        -------
        DetectionResult
            Detections for the image.
        """
        return self.detect_images([image], prompt)[0]

    def detect_images(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        """
        Detect the prompt classes in many images, processed in mini-batches.

        Parameters
        ----------
        images : Sequence[Image.Image]
            Input images of arbitrary size and mode. A sequence that reads an image when asked for it is asked once per
            image, or twice if ``IS_BATCH_PADDED``, which needs every size first.
        prompt : Prompt
            Classes to detect.

        Raises
        ------
        ValueError
            If ``images`` is empty, an image has no pixels, or the prompt uses an unsupported query kind.

        Returns
        -------
        list[DetectionResult]
            One result per image, in input order.
        """
        if not images:
            raise ValueError("images must contain at least one image.")
        prompt.check_kinds(self.supported_prompt_kinds, type(self).__name__)
        # Another sequence may read an image each time it is asked for one; its images are checked by mini-batch.
        if isinstance(images, list | tuple):
            self._check_pixels(images)
        results: dict[int, DetectionResult] = {}
        for indices in self._mini_batches(images):
            mini_batch: list[Image.Image] = [images[index] for index in indices]
            self._check_pixels(mini_batch)
            detections: list[DetectionResult] = self._detect_mini_batch(
                [self._to_rgb(image) for image in mini_batch], prompt
            )
            results.update(zip(indices, detections, strict=True))
        return [results[index] for index in range(len(images))]

    @staticmethod
    def _check_pixels(images: Sequence[Image.Image]) -> None:
        for image in images:
            ImageSize.from_image(image)  # raises a ValueError for an image without pixels

    def _mini_batches(self, images: Sequence[Image.Image]) -> Iterator[Sequence[int]]:
        """
        Split images into mini-batches of at most ``settings.execution.batch_size``, by their indices.
        """
        groups: Iterable[Sequence[int]] = [range(len(images))]
        if self.IS_BATCH_PADDED:
            indices_by_size: dict[ImageSize, list[int]] = {}
            for index, image in enumerate(images):
                indices_by_size.setdefault(ImageSize.from_image(image), []).append(index)
            groups = indices_by_size.values()
        batch_size: int = self.settings.execution.batch_size
        for group in groups:
            for start in range(0, len(group), batch_size):
                yield group[start : start + batch_size]

    @staticmethod
    def _to_rgb(image: Image.Image) -> Image.Image:
        # Imported here because it loads OpenCV and PyTorch, which importing this package does not need.
        from image_container import HighBitDepth, PILImageContainer

        return PILImageContainer.from_pil(image, high_bit_depth=HighBitDepth.STRETCH).value

    def _postprocess(
        self,
        query_probabilities: "torch.Tensor",
        normalized_cxcywh: "torch.Tensor",
        prompt: Prompt,
        image_sizes: Sequence[ImageSize],
    ) -> list[DetectionResult]:
        """
        Give every predicted box its most probable query, then apply the thresholds.

        Parameters
        ----------
        query_probabilities : torch.Tensor
            Probability of every prompt query for every predicted box, shape (B, N, Q).
        normalized_cxcywh : torch.Tensor
            Predicted boxes as (cx, cy, w, h) relative to the image size, shape (B, N, 4).
        prompt : Prompt
            Prompt whose queries the model scored.
        image_sizes : Sequence[ImageSize]
            Size of each source image, one per batch entry.

        Raises
        ------
        ValueError
            If the shapes do not agree with each other or with the number of image sizes.
        FloatingPointError
            If the model predicted NaN, which would otherwise pass as an image without detections.

        Returns
        -------
        list[DetectionResult]
            One result per image, ordered by descending confidence.
        """
        if query_probabilities.ndim != 3 or normalized_cxcywh.shape != (*query_probabilities.shape[:2], 4):
            raise ValueError(
                "query_probabilities and normalized_cxcywh must have shapes (B, N, Q) and (B, N, 4). "
                + f"got {tuple(query_probabilities.shape)} and {tuple(normalized_cxcywh.shape)}"
            )
        if len(image_sizes) != query_probabilities.shape[0]:
            raise ValueError(f"expected {query_probabilities.shape[0]} image sizes. got {len(image_sizes)}")
        best_probabilities, best_query_ids = query_probabilities.float().max(dim=-1)
        confidences: Float64Array = best_probabilities.cpu().numpy().astype(np.float64)
        query_ids: Int64Array = best_query_ids.cpu().numpy().astype(np.int64)
        boxes: Float64Array = normalized_cxcywh.float().cpu().numpy().astype(np.float64)
        is_kept: BoolArray = confidences >= self.settings.thresholds.confidence_threshold
        # The maximum over the queries is NaN when any of them is.
        if bool(np.isnan(confidences).any() or np.isnan(boxes[is_kept]).any()):
            raise FloatingPointError(
                f"{type(self).__name__} predicted NaN in {self.settings.execution.precision}. "
                + "a reduced precision may overflow; try float32."
            )
        return [
            self._suppress_and_sort(
                DetectionResult.from_normalized_cxcywh(
                    normalized_cxcywh=boxes[index][is_kept[index]],
                    confidences=confidences[index][is_kept[index]],
                    query_ids=query_ids[index][is_kept[index]],
                    prompt=prompt,
                    image_size=image_size,
                )
            )
            for index, image_size in enumerate(image_sizes)
        ]

    def _suppress_and_sort(self, result: DetectionResult) -> DetectionResult:
        """
        Apply the optional class-wise NMS and sort by confidence.

        NMS compares output classes, not queries, so overlapping boxes of different queries of one class
        keep only the most confident box.

        Parameters
        ----------
        result : DetectionResult
            Thresholded detections of one image.

        Returns
        -------
        DetectionResult
            Detections ordered by descending confidence.
        """
        nms_iou_threshold: float | None = self.settings.thresholds.nms_iou_threshold
        if nms_iou_threshold is None:
            return result.sort_by_confidence()
        return result.non_maximum_suppression(nms_iou_threshold)
