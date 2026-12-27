# omdet_turbo

## Overview

OmDet-Turbo through `transformers` (`DetectorBackend.OMDET_TURBO`), with text queries. Its vision backbone needs the `omdet-turbo` extra (`timm`).

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `OmDetTurboDetector`. |
| [checkpoint_loader.py](./checkpoint_loader.py) | `OmDetTurboCheckpointLoader`, which loads its checkpoint. |
| [weights.py](./weights.py) | `OMDET_TURBO_WEIGHTS`, the pinned checkpoint with its license and training datasets. |
