# export

## Overview

Export of OWL-ViT and OWLv2 to ONNX, as files for ONNX Runtime or as a Triton model repository, and creation of detectors on the exported models. `OnnxExportSettings` of `inference_engine` chooses the runtime; `DetectorLoader` opens an export when `execution.runtime` is `onnx` or `triton`. An export has the license of the weights it was made from, which its manifest names.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | `DetectorExporter`, which exports a checkpoint. |
| [loader.py](./loader.py) | `DetectorExportLoader`, which creates the detector of an export directory. |
| [manifest.py](./manifest.py) | `DetectorExportManifest`, the text length, runtime and model names of an export. |

## Examples

```python
DetectorExporter().export(settings, Path("exports/owlv2"))
detector = DetectorLoader.load(
    dataclasses.replace(
        settings, weights=WeightsSettings(name="exports/owlv2"), execution=RuntimeSettings(runtime=RuntimeKind.ONNX)
    )
)

# then serve exports/owlv2_triton/model_repository
DetectorExporter().export(
    settings,
    Path("exports/owlv2_triton"),
    OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="owlv2"),
)
detector = DetectorLoader.load(
    dataclasses.replace(
        settings,
        weights=WeightsSettings(name="exports/owlv2_triton"),
        execution=RuntimeSettings(runtime=RuntimeKind.TRITON, triton_url="localhost:8000"),
    )
)
```
