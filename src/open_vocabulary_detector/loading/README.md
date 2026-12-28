# loading

## Overview

How the checkpoint of a backend becomes its detector. Each backend implements `CheckpointLoader` in its `checkpoint_loader.py`, next to `weights.py`, the `model_downloader.ModelCatalog` of the checkpoints it pins with their license. The use policy of the `ModelDownloader` is checked before anything is downloaded.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `CheckpointLoader`, what every backend implements. |
| [transformers.py](./transformers.py) | `TransformersCheckpointLoader`, the shared steps for checkpoints of Hugging Face `transformers`. |
