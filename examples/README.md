# examples

## Overview

Runnable scripts using the package.

## Components

| Component | Description |
| --------- | ----------- |
| [detect_directory.py](./detect_directory.py) | Detects classes in every image of a directory with any backend and weights, or an export run by ONNX Runtime or a Triton server. |

## Examples

```bash
python examples/detect_directory.py images/ --backend yoloe --weights yoloe-26s-seg.pt --classes person bicycle
python examples/detect_directory.py images/ --backend grounding_dino --weights IDEA-Research/grounding-dino-tiny \
    --classes "man riding a bicycle" bicycle "car:car,suv,van,taxi"
python examples/detect_directory.py images/ --backend owl_vit --weights exports/owlv2 --runtime onnx --classes cat dog
python examples/detect_directory.py images/ --backend owl_vit --weights exports/owlv2 --runtime onnx --device cuda \
    --onnx-accelerator tensorrt --tensorrt-fp16 --tensorrt-engine-cache trt_engines --classes cat dog
```
