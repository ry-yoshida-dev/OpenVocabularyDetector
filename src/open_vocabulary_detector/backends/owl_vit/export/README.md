# export

## Overview

Export of OWL-ViT and OWLv2 to ONNX, as files for ONNX Runtime or as a Triton model repository, and creation of detectors on the exported graphs. `OnnxExportSettings` of `inference_engine` chooses the runtime; `DetectorSettings.build` with `runtime: onnx` or `runtime: triton` opens an export. `owl_vit` does not import this package by itself, so running a checkpoint needs nothing of an export.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `DetectorOnnxExporter`, which traces the image and text graphs of a checkpoint and saves them with the processor and manifest. |
| [source.py](./source.py) | `DetectorExportSource`, the graphs, processor and manifest of a checkpoint as `OnnxCheckpointExporter` of `inference_engine` exports them. |
| [loader.py](./loader.py) | `DetectorExportLoader`, which creates the detector of an export directory on graphs of ONNX Runtime or Triton. |
| [manifest.py](./manifest.py) | `DetectorExportManifest`, the architecture, text length, runtime and graph names of an export. |

## Examples

```python
DetectorOnnxExporter().export(settings, Path("exports/owlv2"))
detector = dataclasses.replace(
    settings, weights_path="exports/owlv2", execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX)
).build()

# then serve exports/owlv2_triton/model_repository
DetectorOnnxExporter().export(
    settings,
    Path("exports/owlv2_triton"),
    OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="owlv2"),
)
detector = dataclasses.replace(
    settings,
    weights_path="exports/owlv2_triton",
    execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.TRITON, triton_url="localhost:8000"),
).build()
```
