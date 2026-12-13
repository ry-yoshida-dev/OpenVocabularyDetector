from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import Device, ExportedGraphOptions, OnnxExecutionProvider, Precision, RuntimeKind, TritonProtocol

from .options import DetectionThresholds, DetectorBackend

if TYPE_CHECKING:
    from inference_engine import TritonModelConfig

    from .detector import OpenVocabularyDetector


@dataclass(frozen=True, kw_only=True)
class DetectorSettings:
    """
    Everything needed to load and run a detector, identical for every backend.

    The fields map one-to-one onto the ``detector`` section of the YAML presets in this package,
    so a preset can be turned into settings by any dataclass builder (enums are written by value).

    Attributes
    ----------
    backend : DetectorBackend
        Detector family able to load ``weights_path``.
    weights_path : str
        Hugging Face Hub model id, Ultralytics asset name or local weights path; with ``runtime`` ``ONNX``, a
        directory written by ``export_onnx``, and with ``TRITON``, one written by ``export_triton``.
    thresholds : DetectionThresholds
        Post-processing thresholds.
    batch_size : int
        Number of images per forward pass.
    device : Device
        Device to run on.
    precision : Precision
        Precision of the model weights and image inputs; ``float16`` is GPU only, and the Ultralytics backends
        (``YOLO_WORLD``, ``YOLOE``) run in ``float32`` or ``float16`` only, and exported graphs in ``float32``
        only.
    runtime : RuntimeKind
        Framework running the model: ``PYTORCH`` loads the checkpoint, ``ONNX`` the exported graphs in ONNX Runtime,
        ``TRITON`` calls the exported graphs served by a Triton Inference Server. Only ``OWL_VIT`` is exported.
    onnx_providers : tuple[OnnxExecutionProvider, ...]
        ONNX Runtime providers in priority order for ``runtime`` ``ONNX``, e.g. TensorRT, CUDA and CPU; empty takes
        the providers of ``device``. Ignored by the other runtimes.
    triton_url : str
        ``host:port`` of the Triton server for ``runtime`` ``TRITON``, by default port 8000 for HTTP and 8001 for
        gRPC. Ignored by the other runtimes.
    triton_protocol : TritonProtocol
        Protocol to talk to the Triton server. Ignored by the other runtimes.

    Raises
    ------
    ValueError
        If ``weights_path`` or ``triton_url`` is blank, ``batch_size`` is not positive, ``runtime`` is ``ONNX`` or
        ``TRITON`` with a precision other than ``float32``, or ``onnx_providers`` repeats a provider.
    """

    backend: DetectorBackend
    weights_path: str
    thresholds: DetectionThresholds
    batch_size: int = 8
    device: Device = Device.AUTO
    precision: Precision = Precision.FLOAT32
    runtime: RuntimeKind = RuntimeKind.PYTORCH
    onnx_providers: tuple[OnnxExecutionProvider, ...] = ()
    triton_url: str = "localhost:8000"
    triton_protocol: TritonProtocol = TritonProtocol.HTTP

    def __post_init__(self) -> None:
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")
        if self.runtime is not RuntimeKind.PYTORCH and self.precision is not Precision.FLOAT32:
            raise ValueError(f"exported ONNX graphs run in float32 only. got {self.precision}")
        _ = self.graph_options

    @property
    def graph_options(self) -> ExportedGraphOptions:
        """
        How exported graphs run: ``onnx_providers``, ``triton_url`` and ``triton_protocol``.

        Returns
        -------
        ExportedGraphOptions
            Options opening the graphs of an export directory.

        Raises
        ------
        ValueError
            If ``onnx_providers`` repeats a provider or ``triton_url`` is blank.
        """
        return ExportedGraphOptions(
            onnx_providers=self.onnx_providers, triton_url=self.triton_url, triton_protocol=self.triton_protocol
        )

    def build(self) -> "OpenVocabularyDetector":
        """
        Load the detector of ``backend`` with these settings.

        Only the sub-package of ``backend`` is imported, so Ultralytics is needed only for ``YOLO_WORLD`` and
        ``YOLOE``, and ``timm`` only for ``OMDET_TURBO``. For ``GROUNDING_DINO`` and ``OWL_VIT``, the ``model_type``
        of the checkpoint configuration selects the architecture (Grounding DINO or MM-Grounding-DINO, OWL-ViT or
        OWLv2). With ``ONNX`` and ``TRITON``, the export directory records the architecture.

        Returns
        -------
        OpenVocabularyDetector
            Loaded detector.

        Raises
        ------
        ValueError
            If the checkpoint of ``GROUNDING_DINO`` or ``OWL_VIT`` has an architecture of another backend, or an
            export was made for another backend or runtime.
        ModuleNotFoundError
            If ``backend`` is ``YOLO_WORLD`` or ``YOLOE`` and Ultralytics is not installed.
        ImportError
            If ``backend`` is ``OMDET_TURBO`` and ``timm`` is not installed.
        """
        if self.runtime is not RuntimeKind.PYTORCH:
            from .exports import DetectorExportLoader

            return DetectorExportLoader.load(self)
        match self.backend:
            case DetectorBackend.GROUNDING_DINO:
                from .backends.grounding_dino import GroundingDinoVariant

                return GroundingDinoVariant.of_checkpoint(self.weights_path).build(self)
            case DetectorBackend.OWL_VIT:
                from .backends.owl_vit import OwlVersion

                return OwlVersion.of_checkpoint(self.weights_path).build(self)
            case DetectorBackend.OMDET_TURBO:
                from .backends.omdet_turbo import OmDetTurboDetector

                return OmDetTurboDetector(self)
            case DetectorBackend.FLORENCE2:
                from .backends.florence2 import Florence2Detector

                return Florence2Detector(self)
            case DetectorBackend.YOLO_WORLD:
                from .backends.ultralytics import YoloWorldDetector

                return YoloWorldDetector(self)
            case DetectorBackend.YOLOE:
                from .backends.ultralytics import YoloEDetector

                return YoloEDetector(self)

    def export_onnx(self, directory: Path) -> None:
        """
        Export the image and text graphs of the checkpoint to ONNX files that settings with ``runtime`` ``ONNX``
        load.

        The graphs are exported in float32 from the CPU, whatever ``device`` and ``precision`` say; the processor is
        saved next to them. Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or ``backend`` is not ``OWL_VIT``.
        """
        from .exports import DetectorOnnxExporter

        DetectorOnnxExporter().export(self, directory)

    def export_triton(
        self, directory: Path, model_name_prefix: str | None = None, config: "TritonModelConfig | None" = None
    ) -> None:
        """
        Export the image and text graphs of the checkpoint as two models of a Triton model repository.

        The graphs are exported as by ``export_onnx`` into ``directory/model_repository``, which a Triton server
        serves (``tritonserver --model-repository=...``). ``directory`` keeps the processor and manifest that
        settings with ``runtime`` ``TRITON`` load, the server being reached at ``triton_url``.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        model_name_prefix : str | None
            Prefix of the two model names (``<prefix>_image_encoder`` and ``<prefix>_text_encoder``); None takes the
            last component of ``weights_path``.
        config : TritonModelConfig | None
            Server-side batching, instances and TensorRT of both models; None runs every request as sent with ONNX
            Runtime.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``, ``backend`` is not ``OWL_VIT``, or the model names are not valid
            directory names.
        """
        from .exports import DetectorOnnxExporter

        DetectorOnnxExporter().export_triton(self, directory, model_name_prefix, config)
