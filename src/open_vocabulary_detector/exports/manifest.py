from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from inference_engine import ExportManifest

from ..options import DetectorBackend


@dataclass(frozen=True, kw_only=True)
class DetectorExportManifest(ExportManifest):
    """
    What an export directory holds besides its graphs and processor, saved as ``MANIFEST_FILE``.

    Attributes
    ----------
    backend : DetectorBackend
        Family of the exported checkpoint.
    model_type : str
        Checkpoint ``model_type``, the architecture within the family.
    text_token_limit : int
        Number of tokens the text graph reads, padding included.
    source_weights_path : str
        Checkpoint the graphs were exported from, for reference.
    runtime : RuntimeKind
        ``ONNX`` when the graphs are files of the directory, ``TRITON`` when they are served by Triton.
    image_encoder : str
        Image graph: its file name in the directory, or its Triton model name.
    text_encoder : str
        Text graph: its file name in the directory, or its Triton model name.

    Raises
    ------
    ValueError
        If ``text_token_limit`` is not positive, ``runtime`` is ``PYTORCH``, or a graph name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "detector_export.json"
    EXPORT_KIND: ClassVar[str] = "detector"

    backend: DetectorBackend
    model_type: str
    text_token_limit: int
    source_weights_path: str
    image_encoder: str
    text_encoder: str

    def __post_init__(self) -> None:
        if self.text_token_limit <= 0:
            raise ValueError(f"text_token_limit must be positive. got {self.text_token_limit}")
        super().__post_init__()

    def recorded_graphs(self) -> Mapping[str, str]:
        """
        Name of every graph of the export.

        Returns
        -------
        Mapping[str, str]
            File names or Triton model names, by the role of the graph.
        """
        return {"image_encoder": self.image_encoder, "text_encoder": self.text_encoder}
