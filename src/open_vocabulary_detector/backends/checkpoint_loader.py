from abc import ABC, abstractmethod
from typing import ClassVar

from model_downloader import ModelCatalog, ModelDownloader

from ..detector import OpenVocabularyDetector
from ..settings import DetectorSettings


class CheckpointLoader(ABC):
    """
    Loads the checkpoints of a backend into its detector, run by PyTorch.

    Attributes
    ----------
    WEIGHTS : ModelCatalog
        Checkpoints of the backend that are pinned, verified and licensed.
    """

    WEIGHTS: ClassVar[ModelCatalog]

    @classmethod
    @abstractmethod
    def load(cls, settings: DetectorSettings, model_downloader: ModelDownloader) -> OpenVocabularyDetector:
        """
        Load the detector of a checkpoint, checking the intended use before anything is downloaded.

        Parameters
        ----------
        settings : DetectorSettings
            Settings naming the checkpoint.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        OpenVocabularyDetector
            Detector on the device and precision of the settings.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If the backend does not run the checkpoint or the settings.
        """
