# owl_vit

## Overview

OWL-ViT and OWLv2 through `transformers` (`DetectorBackend.OWL_VIT`), with text and visual queries, also mixed. The checkpoint's `model_type` selects the version. The image and text encoders are separate models run by any `ModelRuntime`, so PyTorch, ONNX Runtime and Triton share the scoring; [export/](../../export/README.md) exports them.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `OwlDetector`, for both versions, scoring patches against queries on the outputs of the encoders. |
| [image_encoder.py](./image_encoder.py) | `OwlImageEncoder`: boxes, class embeddings and logit shift and scale of every patch. |
| [text_encoder.py](./text_encoder.py) | `OwlTextEncoder`: query embeddings. |
| [checkpoint_loader.py](./checkpoint_loader.py) | `OwlCheckpointLoader`, which loads both versions. |
| [weights.py](./weights.py) | `OWL_VIT_WEIGHTS`, the pinned checkpoints with their license and training datasets. |
| [input_box_mapper.py](./input_box_mapper.py) | `InputBoxMapper`, which maps boxes between an image and the model input. |
| [box_query_selector.py](./box_query_selector.py) | `OwlBoxQuerySelector`, which picks the embedding representing a reference box. |
