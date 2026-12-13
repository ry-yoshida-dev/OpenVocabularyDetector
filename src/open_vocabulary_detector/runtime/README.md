# runtime

## Overview

Runtime-independent handling of model outputs. Models are executed by `inference_engine.TorchRuntime`, which every
current backend holds.

## Components

| Component | Description |
| --------- | ----------- |
| [query_prediction.py](./query_prediction.py) | `QueryPrediction`, the best query of every predicted box, converted to `RawDetections`. |
