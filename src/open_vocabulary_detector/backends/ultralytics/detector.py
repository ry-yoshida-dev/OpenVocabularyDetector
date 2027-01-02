from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar, override

import numpy as np
import torch
from array_type import UInt8Array
from image_tools import ImageSize
from inference_engine import Precision, TorchDevicePlacement
from PIL import Image
from ultralytics.engine.model import Model
from ultralytics.engine.results import Results

from ...detector import OpenVocabularyDetector
from ...prompt import Prompt
from ...results import DetectionResult
from ..prompt_lock import PromptLock


@dataclass(eq=False, kw_only=True)
class UltralyticsDetector[ModelT: Model](OpenVocabularyDetector):
    """
    Base of detectors whose queries are baked into an Ultralytics model.

    The model holds the queries of one prompt at a time, as its "classes". A prompt is applied to the model
    only when it differs from the active one, so reusing one prompt across
    many batches avoids re-configuring the model. Thresholding and query-wise NMS run
    inside Ultralytics (YOLOE would otherwise switch to class-agnostic NMS); the predicted query ids are then
    folded into output classes and NMS runs again per class, like every other backend.
    Ultralytics keeps at most its default ``max_det`` detections per image, which depends on its version.

    Attributes
    ----------
    model : ModelT
        Loaded Ultralytics model.
    placement : TorchDevicePlacement
        Device Ultralytics runs the model on.
    """

    IS_BATCH_PADDED: ClassVar[bool] = True
    DISABLED_NMS_IOU_THRESHOLD: ClassVar[float] = 1.0
    HALF_PRECISION_QUANTIZE_BITS: ClassVar[int] = 16

    model: ModelT
    placement: TorchDevicePlacement
    _active_prompt: Prompt | None = field(default=None, init=False, repr=False)
    _prompt_lock: PromptLock = field(default_factory=PromptLock, init=False, repr=False)

    @abstractmethod
    def _apply_prompt(self, prompt: Prompt) -> None:
        """
        Configure the model to score the queries of a prompt, in query-id order.

        Parameters
        ----------
        prompt : Prompt
            Prompt to activate.
        """

    def _activate(self, prompt: Prompt) -> None:
        if self._active_prompt != prompt:
            self._apply_prompt(prompt)
            self._active_prompt = prompt

    @override
    def _detect_mini_batch(
        self,
        images: Sequence[Image.Image],
        prompt: Prompt,
    ) -> list[DetectionResult]:
        with self._prompt_lock:
            self._activate(prompt)
            return self._detect_active_prompt(images, prompt)

    def _detect_active_prompt(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        nms_iou_threshold: float | None = self.settings.thresholds.nms_iou_threshold
        predictions: list[Results] = [
            prediction
            for prediction in self.model.predict(
                source=[self._to_bgr(image) for image in images],
                conf=self.settings.thresholds.confidence_threshold,
                iou=self.DISABLED_NMS_IOU_THRESHOLD if nms_iou_threshold is None else nms_iou_threshold,
                device=str(self.placement.device),
                quantize=self.HALF_PRECISION_QUANTIZE_BITS
                if self.settings.execution.precision is Precision.FLOAT16
                else None,
                agnostic_nms=False,
                verbose=False,
            )
            if isinstance(prediction, Results)
        ]
        return [
            self._suppress_and_sort(self._build_result(prediction, prompt, ImageSize.from_image(image)))
            for prediction, image in zip(predictions, images, strict=True)
        ]

    @staticmethod
    def _to_bgr(image: Image.Image) -> UInt8Array:
        """
        Pixels of an RGB image in the channel order Ultralytics expects of arrays.

        Ultralytics rotates a PIL image by its EXIF orientation, so its boxes would not refer to the given image.

        Parameters
        ----------
        image : Image.Image
            RGB image.

        Returns
        -------
        UInt8Array
            BGR pixels, shape (H, W, 3).
        """
        return np.ascontiguousarray(np.asarray(image, dtype=np.uint8)[..., ::-1])

    @staticmethod
    def _build_result(
        prediction: Results,
        prompt: Prompt,
        image_size: ImageSize,
    ) -> DetectionResult:
        if prediction.boxes is None:
            return DetectionResult.empty(prompt=prompt, image_size=image_size)
        return DetectionResult.from_xyxy(
            xyxy=torch.as_tensor(prediction.boxes.xyxy).cpu().numpy().astype(np.float64),
            confidences=torch.as_tensor(prediction.boxes.conf).cpu().numpy().astype(np.float64),
            query_ids=torch.as_tensor(prediction.boxes.cls).cpu().numpy().astype(np.int64),
            prompt=prompt,
            image_size=image_size,
        )
