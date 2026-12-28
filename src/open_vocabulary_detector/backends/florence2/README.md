# florence2

## Overview

Florence-2 through `transformers` (`DetectorBackend.FLORENCE2`), using its `<OPEN_VOCABULARY_DETECTION>` task. Every text query is generated separately, and every box has confidence `1.0`.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `Florence2Detector`. |
| [checkpoint_loader.py](./checkpoint_loader.py) | `Florence2CheckpointLoader`, which loads its checkpoints. |
| [weights.py](./weights.py) | `FLORENCE2_WEIGHTS`, the pinned checkpoints with their license and training datasets. |
| [location_parser.py](./location_parser.py) | `LocationParser`, which reads generated location tokens into boxes. |
| [task_text_writer.py](./task_text_writer.py) | `TaskTextWriter`: writes the text of a task with its image placeholder tokens; also used by OpenVocabularySegmentation. |
| [token_generator.py](./token_generator.py) | `TokenGenerator`, the typed protocol of `generate`. |
