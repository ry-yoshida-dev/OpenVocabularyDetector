from typing import ClassVar

from transformers import (
    Owlv2ForObjectDetection,
    Owlv2Model,
    Owlv2Processor,
    OwlViTForObjectDetection,
    OwlViTModel,
    OwlViTProcessor,
)

from ..detector import OwlDetector
from ..image_fitting import ImageFitting


class Owlv2Detector(OwlDetector):
    """
    OWLv2 detector backed by ``transformers.Owlv2ForObjectDetection``.

    The processor pads every image at the bottom and right to a square before resizing it, so the model predicts
    boxes relative to that square; they are rescaled to the image, and reference boxes are mapped into it.
    """

    IMAGE_FITTING: ClassVar[ImageFitting] = ImageFitting.PAD_TO_SQUARE

    @classmethod
    def _load_processor(cls, weights_path: str) -> OwlViTProcessor | Owlv2Processor:
        return Owlv2Processor.from_pretrained(weights_path)

    @classmethod
    def _load_model(cls, weights_path: str) -> OwlViTForObjectDetection | Owlv2ForObjectDetection:
        return Owlv2ForObjectDetection.from_pretrained(weights_path)

    @staticmethod
    def _backbone(model: OwlViTForObjectDetection | Owlv2ForObjectDetection) -> OwlViTModel | Owlv2Model:
        if not isinstance(model, Owlv2ForObjectDetection):
            raise TypeError(f"Owlv2Detector needs a Owlv2ForObjectDetection. got {type(model).__name__}")
        return model.owlv2
