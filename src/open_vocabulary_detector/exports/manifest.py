from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from inference_engine import ExportManifestFile, RuntimeKind

from ..options import DetectorBackend


@dataclass(frozen=True, kw_only=True)
class DetectorExportManifest:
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
    TRITON_REPOSITORY_DIRECTORY: ClassVar[str] = ExportManifestFile.TRITON_REPOSITORY_DIRECTORY

    backend: DetectorBackend
    model_type: str
    text_token_limit: int
    source_weights_path: str
    runtime: RuntimeKind
    image_encoder: str
    text_encoder: str

    def __post_init__(self) -> None:
        if self.text_token_limit <= 0:
            raise ValueError(f"text_token_limit must be positive. got {self.text_token_limit}")
        ExportManifestFile.require_graphs(
            self.runtime, {"image_encoder": self.image_encoder, "text_encoder": self.text_encoder}
        )

    @classmethod
    def read(cls, directory: Path) -> "DetectorExportManifest":
        """
        Read the manifest of an export directory.

        Parameters
        ----------
        directory : Path
            Export directory.

        Returns
        -------
        DetectorExportManifest
            Recorded manifest.

        Raises
        ------
        FileNotFoundError
            If the directory has no manifest.
        KeyError
            If a value is missing.
        TypeError
            If a value has the wrong type.
        ValueError
            If an enum value is unknown or a value is invalid.
        """
        document: ExportManifestFile = ExportManifestFile.read(directory, cls.MANIFEST_FILE, "detector")
        return cls(
            backend=document.enum("backend", DetectorBackend),
            model_type=document.string("model_type"),
            text_token_limit=document.integer("text_token_limit"),
            source_weights_path=document.string("source_weights_path"),
            runtime=document.enum("runtime", RuntimeKind),
            image_encoder=document.string("image_encoder"),
            text_encoder=document.string("text_encoder"),
        )

    def write(self, directory: Path) -> None:
        """
        Save the manifest into an export directory.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        """
        ExportManifestFile.write(directory, self.MANIFEST_FILE, self)
