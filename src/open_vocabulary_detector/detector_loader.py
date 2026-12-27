from inference_engine import RuntimeKind
from model_downloader import ModelDownloader

from .backends import DetectorBackend
from .detector import OpenVocabularyDetector
from .settings import DetectorSettings


class DetectorLoader:
    """
    Loads the detector of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or Triton.
    """

    @staticmethod
    def load(settings: DetectorSettings, model_downloader: ModelDownloader | None = None) -> OpenVocabularyDetector:
        """
        Load a detector, importing the sub-package of its backend only.

        Ultralytics is therefore needed only for ``YOLO_WORLD`` and ``YOLOE``, and ``timm`` only for ``OMDET_TURBO``.

        The intended use is checked first, before anything is downloaded, against the licensing of the weights: their
        license combined with the terms of their training datasets for pinned weights, ``weights.license`` or else
        ``license_kit.UNDECLARED_LICENSE`` for any other. For an export, the use is checked for the weights it was
        made from.

        Parameters
        ----------
        settings : DetectorSettings
            Backend, weights, thresholds and how the detector runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings (token source, cache directory, offline mode) and use policy; None takes
            ``ModelDownloader()``, which checks no use. Ultralytics downloads its assets itself, without these Hub
            settings.

        Returns
        -------
        OpenVocabularyDetector
            Loaded detector.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        ValueError
            If the backend does not run with the runtime or precision of the settings, the checkpoint has an
            architecture of another backend, pinned weights are given a license or revision, or an export was made for
            another runtime.
        FileNotFoundError
            If the runtime is ``ONNX`` or ``TRITON`` and ``weights.name`` is not an export directory.
        OSError
            If a ``transformers`` checkpoint cannot be found, or has only pickled weights and
            ``weights.is_pickle_allowed`` is False.
        ModuleNotFoundError
            If the backend is ``YOLO_WORLD`` or ``YOLOE`` and Ultralytics is not installed.
        ImportError
            If the backend is ``OMDET_TURBO`` and ``timm`` is not installed.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        match settings.execution.runtime:
            case RuntimeKind.PYTORCH:
                return settings.backend.checkpoint_loader.load(settings, downloader)
            case RuntimeKind.ONNX | RuntimeKind.TRITON:
                if settings.backend is not DetectorBackend.OWL_VIT:
                    raise ValueError(
                        f"{settings.backend} detectors run with runtime {RuntimeKind.PYTORCH} only. "
                        + f"got {settings.execution.runtime}"
                    )
                # Imported here because it loads transformers, which the Ultralytics backends do not need.
                from .export import DetectorExportLoader

                return DetectorExportLoader.load(settings, downloader)
