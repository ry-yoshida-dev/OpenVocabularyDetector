# exports

## Overview

Export of detector graphs to ONNX, as files for ONNX Runtime or as a Triton model repository, and creation of detectors on the exported graphs. Reached through `DetectorSettings.export_onnx`, `DetectorSettings.export_triton` and `DetectorSettings.build` with `runtime: onnx` or `runtime: triton`, so importing the package loads neither `transformers`, ONNX Runtime nor `tritonclient`. OWL-ViT and OWLv2 are exported; the other backends fuse text and image inside one model or generate text.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `DetectorOnnxExporter`, which traces the image and text graphs of a checkpoint and saves them with the processor and manifest. |
| [loader.py](./loader.py) | `DetectorExportLoader`, which creates the detector of an export directory on graphs of ONNX Runtime or Triton. |
| [manifest.py](./manifest.py) | `DetectorExportManifest`, the architecture, text length, runtime and graph names of an export. |

## Examples

```python
settings.export_onnx(Path("exports/owlv2"))
detector = dataclasses.replace(settings, weights_path="exports/owlv2", runtime=RuntimeKind.ONNX).build()

settings.export_triton(Path("exports/owlv2_triton"), "owlv2")  # serve exports/owlv2_triton/model_repository
detector = dataclasses.replace(
    settings, weights_path="exports/owlv2_triton", runtime=RuntimeKind.TRITON, triton_url="localhost:8000"
).build()
```
