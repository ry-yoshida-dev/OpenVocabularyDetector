import json
import os
import string
import tempfile
from pathlib import Path
from typing import cast

import pytest
import torch
from transformers import (
    BartTokenizer,
    BertTokenizer,
    CLIPImageProcessor,
    CLIPTokenizer,
    DetrImageProcessor,
    Florence2Config,
    Florence2ForConditionalGeneration,
    Florence2Processor,
    GroundingDinoConfig,
    GroundingDinoForObjectDetection,
    GroundingDinoImageProcessor,
    GroundingDinoProcessor,
    MMGroundingDinoConfig,
    MMGroundingDinoForObjectDetection,
    OmDetTurboConfig,
    OmDetTurboForObjectDetection,
    OmDetTurboProcessor,
    Owlv2Config,
    Owlv2ForObjectDetection,
    Owlv2ImageProcessor,
    Owlv2Processor,
    OwlViTConfig,
    OwlViTForObjectDetection,
    OwlViTImageProcessor,
    OwlViTProcessor,
)

# Ultralytics writes its settings when it is imported, which must not touch those of the user.
os.environ["YOLO_CONFIG_DIR"] = tempfile.mkdtemp(prefix="ultralytics_settings_")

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


@pytest.fixture(scope="session")
def grounding_dino_checkpoints(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Directory of tiny random Grounding DINO and MM-Grounding-DINO checkpoints with their processor, by ``model_type``.
    """
    directory: Path = tmp_path_factory.mktemp("grounding_dino")
    vocabulary_path: Path = directory / "vocab.txt"
    vocabulary_path.write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n.\n?\ncat\ndog\ntraffic\ncone\n",
        encoding="utf-8",
    )
    processor: GroundingDinoProcessor = GroundingDinoProcessor(
        GroundingDinoImageProcessor(size={"shortest_edge": 64, "longest_edge": 96}),
        BertTokenizer(vocab=str(vocabulary_path)),
    )
    configuration: dict[str, object] = {
        "backbone_config": {
            "model_type": "swin",
            "embed_dim": 8,
            "depths": [1, 1, 1, 1],
            "num_heads": [1, 1, 1, 1],
            "out_features": ["stage2", "stage3", "stage4"],
        },
        "text_config": {
            "model_type": "bert",
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "intermediate_size": 32,
        },
        "d_model": 32,
        "encoder_layers": 1,
        "decoder_layers": 2,
        "encoder_ffn_dim": 32,
        "decoder_ffn_dim": 32,
        "encoder_attention_heads": 2,
        "decoder_attention_heads": 2,
        "num_queries": 40,
    }
    torch.manual_seed(0)
    model: GroundingDinoForObjectDetection | MMGroundingDinoForObjectDetection
    for model in (
        GroundingDinoForObjectDetection(GroundingDinoConfig.from_dict(configuration)),
        MMGroundingDinoForObjectDetection(MMGroundingDinoConfig.from_dict(configuration)),
    ):
        model.save_pretrained(directory / model.config.model_type)
        processor.save_pretrained(directory / model.config.model_type)
    return directory


@pytest.fixture(scope="session")
def omdet_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Tiny random OmDet-Turbo checkpoint with its processor, on a ``transformers`` Swin backbone that needs no ``timm``.
    """
    directory: Path = tmp_path_factory.mktemp("omdet_turbo")
    size: dict[str, int] = {"height": 64, "width": 64}
    torch.manual_seed(0)
    OmDetTurboForObjectDetection(
        OmDetTurboConfig(
            text_config={
                "model_type": "clip_text_model",
                **TEXT_CONFIG,
                "max_position_embeddings": 77,
                "projection_dim": 32,
            },
            backbone_config={
                "model_type": "swin",
                "image_size": 64,
                "window_size": 4,
                "embed_dim": 8,
                "depths": [1, 1, 1, 1],
                "num_heads": [1, 1, 1, 1],
                "out_indices": [2, 3, 4],
            },
            apply_layernorm_after_vision_backbone=False,
            image_size=64,
            text_projection_in_dim=32,
            text_projection_out_dim=32,
            class_embed_dim=32,
            task_encoder_hidden_dim=32,
            num_queries=12,
            encoder_hidden_dim=64,
            decoder_hidden_dim=64,
            vision_features_channels=[64, 64, 64],
            encoder_in_channels=[16, 32, 64],
            encoder_dim_feedforward=32,
            decoder_dim_feedforward=32,
            encoder_attention_heads=2,
            decoder_num_heads=2,
            decoder_num_layers=2,
        )
    ).save_pretrained(directory)
    OmDetTurboProcessor(
        DetrImageProcessor(size=size, do_pad=False), clip_tokenizer(directory / "vocabulary")
    ).save_pretrained(directory)
    return directory


@pytest.fixture(scope="session")
def florence2_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Tiny random Florence-2 checkpoint with its processor, whose vocabulary is mostly location tokens, so that the random
    model writes boxes.
    """
    directory: Path = tmp_path_factory.mktemp("florence2")
    tokens: list[str] = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "\u0120", ".", *string.ascii_letters]
    vocabulary_path: Path = directory / "vocab.json"
    merges_path: Path = directory / "merges.txt"
    vocabulary_path.write_text(json.dumps({token: index for index, token in enumerate(tokens)}), encoding="utf-8")
    merges_path.write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer: BartTokenizer = BartTokenizer(
        vocab=str(vocabulary_path), merges=str(merges_path), extra_special_tokens={"image_token": "<image>"}
    )
    tokenizer.add_tokens([f"<loc_{index}>" for index in range(1000)])
    torch.manual_seed(0)
    Florence2ForConditionalGeneration(
        Florence2Config.from_dict(
            {
                "vision_config": {
                    "model_type": "florence_vision",
                    "depths": [1, 1, 1, 1],
                    "embed_dim": [8, 16, 32, 32],
                    "num_heads": [1, 2, 2, 2],
                    "num_groups": [1, 2, 2, 2],
                    "projection_dim": 32,
                    "window_size": 4,
                },
                "text_config": {
                    "model_type": "bart",
                    "vocab_size": len(tokenizer),
                    "d_model": 32,
                    "encoder_layers": 1,
                    "decoder_layers": 1,
                    "encoder_ffn_dim": 32,
                    "decoder_ffn_dim": 32,
                    "encoder_attention_heads": 2,
                    "decoder_attention_heads": 2,
                    "init_std": 0.6,
                },
                "image_token_id": tokenizer.convert_tokens_to_ids("<image>"),
                "pad_token_id": 1,
                "bos_token_id": 0,
                "eos_token_id": 2,
                "decoder_start_token_id": 2,
            }
        )
    ).save_pretrained(directory)
    size: dict[str, int] = {"height": 64, "width": 64}
    # A 64 pixel image leaves a 2x2 feature map, to which the model adds the average of its patches.
    image_processor: CLIPImageProcessor = cast(
        CLIPImageProcessor,
        CLIPImageProcessor.from_dict({"size": size, "do_center_crop": False, "image_seq_length": 5}),
    )
    Florence2Processor(image_processor, tokenizer).save_pretrained(directory)
    return directory
