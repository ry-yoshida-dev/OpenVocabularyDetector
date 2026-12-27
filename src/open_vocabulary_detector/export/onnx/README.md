# onnx

## Overview

Export of OWL-ViT and OWLv2 checkpoints to ONNX, by the export steps of `inference_engine`.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `DetectorExporter`, which exports the checkpoint of `DetectorSettings`. |
| [source.py](./source.py) | `OwlOnnxSource`: the models of a checkpoint, and what is saved with them. |
