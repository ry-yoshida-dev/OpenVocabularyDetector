from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest

from ..backends import DetectorBackend


@dataclass(frozen=True, kw_only=True)
class DetectorExportManifest(ExportManifest):
    """
    What an export directory holds besides its models and processor, saved as ``MANIFEST_FILE``.

    Attributes
    ----------
    backend : DetectorBackend
        Family of the exported checkpoint.
    model_type : str
        Checkpoint ``model_type``, for reference.
    text_token_limit : int
        Number of tokens the text encoder reads, padding included.
    source_weights_path : str
        ``weights.name`` of the settings the models were exported with, whose license an export has.
    runtime : RuntimeKind
        ``ONNX`` when the models are files of the directory, ``TRITON`` when they are served by Triton.
    image_encoder : str
        Image encoder: its file name in the directory, or its Triton model name.
    text_encoder : str
        Text encoder: its file name in the directory, or its Triton model name.

    Raises
    ------
    ValueError
        If ``text_token_limit`` is not positive, ``runtime`` is ``PYTORCH``, or a model name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "detector_export.json"
    EXPORT_KIND: ClassVar[str] = "detector"
    IMAGE_ENCODER: ClassVar[str] = "image_encoder"
    TEXT_ENCODER: ClassVar[str] = "text_encoder"

    backend: DetectorBackend
    model_type: str
    text_token_limit: int
    source_weights_path: str
    image_encoder: str
    text_encoder: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.text_token_limit <= 0:
            raise ValueError(f"text_token_limit must be positive. got {self.text_token_limit}")

    @override
    def recorded_models(self) -> dict[str, str]:
        return {self.IMAGE_ENCODER: self.image_encoder, self.TEXT_ENCODER: self.text_encoder}
