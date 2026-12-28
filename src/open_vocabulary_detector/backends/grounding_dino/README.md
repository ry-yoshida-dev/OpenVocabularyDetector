# grounding_dino

## Overview

Grounding DINO and MM-Grounding-DINO (also LLMDet) through `transformers` (`DetectorBackend.GROUNDING_DINO`), with text queries joined into one caption. The checkpoint's `model_type` selects the architecture.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `GroundingDinoDetector`, for both architectures. |
| [checkpoint_loader.py](./checkpoint_loader.py) | `GroundingDinoCheckpointLoader`, which loads both architectures. |
| [weights.py](./weights.py) | `GROUNDING_DINO_WEIGHTS`, the pinned checkpoints with their license and training datasets. |
| [separate_box_heads.py](./separate_box_heads.py) | `MMGroundingDinoWithSeparateBoxHeads`, MM-Grounding-DINO keeping per-layer box heads. |
| [caption.py](./caption.py) | `GroundingCaption`, the caption joined from text queries. |
| [tokenized_caption.py](./tokenized_caption.py) | `TokenizedCaption`, a caption's tokens and their mapping to queries. |
