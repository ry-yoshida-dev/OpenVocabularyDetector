from abc import abstractmethod
from typing import override

from inference_engine import TorchDevicePlacement
from license_kit import LicenseExpression
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase, ProcessorMixin

from ..detector import OpenVocabularyDetector
from ..settings import DetectorSettings
from .checkpoint_loader import CheckpointLoader


class TransformersCheckpointLoader[ModelT: PreTrainedModel, ProcessorT: ProcessorMixin](CheckpointLoader):
    """
    Loads the checkpoints Hugging Face ``transformers`` reads: a pinned one, a local folder, or any Hub repository.
    """

    @classmethod
    @override
    def load(cls, settings: DetectorSettings, model_downloader: ModelDownloader) -> OpenVocabularyDetector:
        placement: TorchDevicePlacement = TorchDevicePlacement(settings.execution.device, settings.execution.precision)
        location: TransformersLocation = model_downloader.locate(cls.WEIGHTS, settings.weights)
        model, processor = cls.load_parts(location)
        return cls._detector(settings, location.license, placement, model, processor)

    @classmethod
    @abstractmethod
    def load_parts(cls, location: TransformersLocation) -> tuple[ModelT, ProcessorT]:
        """
        Load the model and processor of a checkpoint whose use has been checked.

        Parameters
        ----------
        location : TransformersLocation
            Where ``ModelDownloader.locate`` found the checkpoint.

        Returns
        -------
        tuple[ModelT, ProcessorT]
            Model on the CPU, and processor.

        Raises
        ------
        ValueError
            If the checkpoint has an architecture of another backend.
        OSError
            If the checkpoint cannot be found, has no tokenizer vocabulary, or has only pickled weights and those are not
            allowed.
        """

    @classmethod
    @abstractmethod
    def _detector(
        cls,
        settings: DetectorSettings,
        license: LicenseExpression,
        placement: TorchDevicePlacement,
        model: ModelT,
        processor: ProcessorT,
    ) -> OpenVocabularyDetector:
        """
        Put a loaded model on its device and build the detector running it.
        """

    @classmethod
    def _load_model(cls, location: TransformersLocation, model_classes: tuple[type[ModelT], ...]) -> ModelT:
        """
        Load the checkpoint as the one of ``model_classes`` its ``model_type`` names; a ValueError if there is none.
        """
        loader: TransformersLoader = TransformersLoader(location.keywords, is_pickle_allowed=location.is_pickle_allowed)
        model_type: str = loader.load_model_type()
        supported: dict[str, type[ModelT]] = {
            model.config_class.model_type: model for model in model_classes if model.config_class is not None
        }
        if model_type not in supported:
            raise ValueError(
                f"{loader.location} is a {model_type} checkpoint, which belongs to another backend. "
                + f"this one loads: {', '.join(supported)}"
            )
        return loader.load_model(supported[model_type])

    @classmethod
    def _load_processor(cls, location: TransformersLocation, processor_class: type[ProcessorT]) -> ProcessorT:
        processor: ProcessorT = processor_class.from_pretrained(**location.keywords)
        cls.check_vocabulary(processor.tokenizer, location.keywords["pretrained_model_name_or_path"])
        return processor

    @staticmethod
    def check_vocabulary(tokenizer: PreTrainedTokenizerBase, location: str) -> None:
        """
        Refuse a tokenizer loaded without its vocabulary, which reads every query as the same unknown token.

        ``transformers`` makes a vocabulary of the special tokens alone when the files of the vocabulary are missing,
        as in a folder copied in part, and says nothing.

        Parameters
        ----------
        tokenizer : PreTrainedTokenizerBase
            Loaded tokenizer.
        location : str
            Where it was loaded from, named by the error.

        Raises
        ------
        FileNotFoundError
            If the vocabulary holds special tokens only.
        """
        if tokenizer.vocab_size <= len(tokenizer.all_special_tokens):
            raise FileNotFoundError(f"{location} has no tokenizer vocabulary, such as tokenizer.json.")
