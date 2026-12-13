import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, cast

from inference_engine import RuntimeKind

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
    TRITON_REPOSITORY_DIRECTORY: ClassVar[str] = "model_repository"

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
        if self.runtime is RuntimeKind.PYTORCH:
            raise ValueError(f"an export holds graphs for ONNX Runtime or Triton. got {self.runtime}")
        if not self.image_encoder.strip() or not self.text_encoder.strip():
            raise ValueError("image_encoder and text_encoder must not be blank.")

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
        path: Path = directory / cls.MANIFEST_FILE
        if not path.is_file():
            raise FileNotFoundError(f"{directory} is not a detector export: {cls.MANIFEST_FILE} is missing.")
        document: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise TypeError(f"{path} must hold a JSON object.")
        values: dict[str, object] = cast(dict[str, object], document)
        return cls(
            backend=DetectorBackend(cls._typed(values, "backend", str)),
            model_type=cls._typed(values, "model_type", str),
            text_token_limit=cls._typed(values, "text_token_limit", int),
            source_weights_path=cls._typed(values, "source_weights_path", str),
            runtime=RuntimeKind(cls._typed(values, "runtime", str)),
            image_encoder=cls._typed(values, "image_encoder", str),
            text_encoder=cls._typed(values, "text_encoder", str),
        )

    def write(self, directory: Path) -> None:
        """
        Save the manifest into an export directory.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        """
        (directory / self.MANIFEST_FILE).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def _typed[ValueT](values: dict[str, object], key: str, value_type: type[ValueT]) -> ValueT:
        if key not in values:
            raise KeyError(f"the detector export manifest lacks {key!r}.")
        value: object = values[key]
        if not isinstance(value, value_type) or isinstance(value, bool):
            raise TypeError(f"{key} must be {value_type}. got {value!r}")
        return value
