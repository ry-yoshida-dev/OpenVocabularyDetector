import json
from pathlib import Path

import pytest
import torch
from transformers import (
    CLIPTokenizer,
    Owlv2Config,
    Owlv2ForObjectDetection,
    Owlv2ImageProcessor,
    Owlv2Processor,
    OwlViTConfig,
    OwlViTForObjectDetection,
    OwlViTImageProcessor,
    OwlViTProcessor,
)

VISION_CONFIG: dict[str, int] = {
    "hidden_size": 32,
    "intermediate_size": 37,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "image_size": 32,
    "patch_size": 8,
}
TEXT_CONFIG: dict[str, int] = {
    "vocab_size": 16,
    "hidden_size": 32,
    "intermediate_size": 37,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "max_position_embeddings": 12,
    "bos_token_id": 13,
    "eos_token_id": 14,
    "pad_token_id": 14,
}
# OWL masks queries whose first token id is 0, as real CLIP vocabularies never start a text with it.
CLIP_VOCABULARY: dict[str, int] = {
    "!": 0,
    "x": 1,
    "a</w>": 2,
    "c": 3,
    "a": 4,
    "t</w>": 5,
    "ca": 6,
    "cat</w>": 7,
    "d": 8,
    "o": 9,
    "g</w>": 10,
    "do": 11,
    "dog</w>": 12,
    "<|startoftext|>": 13,
    "<|endoftext|>": 14,
}
CLIP_MERGES: list[str] = ["c a", "ca t</w>", "d o", "do g</w>"]
# The class head compares image and text embeddings of the text hidden size, as every OWL checkpoint does; a small
# initialization keeps the random boxes near their patches, so no box degenerates and is dropped.
PROJECTION_DIM: int = 32
INITIALIZER_FACTOR: float = 0.1


def clip_tokenizer(directory: Path) -> CLIPTokenizer:
    directory.mkdir(parents=True)
    vocabulary_path: Path = directory / "vocab.json"
    merges_path: Path = directory / "merges.txt"
    vocabulary_path.write_text(json.dumps(CLIP_VOCABULARY), encoding="utf-8")
    merges_path.write_text("\n".join(CLIP_MERGES) + "\n", encoding="utf-8")
    return CLIPTokenizer(vocab=str(vocabulary_path), merges=str(merges_path))


@pytest.fixture(scope="session")
def checkpoint_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Directory of tiny random OWL-ViT (``owlvit``) and OWLv2 (``owlv2``) checkpoints with their processors.
    """
    directory: Path = tmp_path_factory.mktemp("checkpoints")
    tokenizer: CLIPTokenizer = clip_tokenizer(directory / "vocabulary")
    size: dict[str, int] = {"height": 32, "width": 32}
    torch.manual_seed(0)
    OwlViTForObjectDetection(
        OwlViTConfig(
            text_config=TEXT_CONFIG,
            vision_config=VISION_CONFIG,
            projection_dim=PROJECTION_DIM,
            initializer_factor=INITIALIZER_FACTOR,
        )
    ).save_pretrained(directory / "owlvit")
    OwlViTProcessor(
        image_processor=OwlViTImageProcessor(size=size, crop_size=size), tokenizer=tokenizer
    ).save_pretrained(directory / "owlvit")
    Owlv2ForObjectDetection(
        Owlv2Config(
            text_config=TEXT_CONFIG,
            vision_config=VISION_CONFIG,
            projection_dim=PROJECTION_DIM,
            initializer_factor=INITIALIZER_FACTOR,
        )
    ).save_pretrained(directory / "owlv2")
    Owlv2Processor(image_processor=Owlv2ImageProcessor(size=size), tokenizer=tokenizer).save_pretrained(
        directory / "owlv2"
    )
    return directory
