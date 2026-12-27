from dataclasses import dataclass
from typing import ClassVar, override

from ultralytics.models.yolo.model import YOLOWorld

from ....prompt import Prompt
from ...backend import DetectorBackend
from ..detector import UltralyticsDetector


@dataclass(eq=False, kw_only=True)
class YoloWorldDetector(UltralyticsDetector[YOLOWorld]):
    """
    YOLO-World detector backed by Ultralytics.

    The CLIP text encoder is cached by Ultralytics, so switching vocabularies
    only re-encodes the text queries.
    """

    BACKEND: ClassVar[DetectorBackend] = DetectorBackend.YOLO_WORLD

    @override
    def _apply_prompt(self, prompt: Prompt) -> None:
        self.model.set_classes(list(prompt.query_texts))
