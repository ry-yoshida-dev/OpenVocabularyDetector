# cache

## Overview

Query embeddings of OWL-ViT, OWLv2 and YOLOE, cached per text query and per visual reference, so prompts that share queries do not recompute them.

## Components

| Component | Description |
| --------- | ----------- |
| [per_key.py](./per_key.py) | `EmbeddingCache`, embeddings computed per key and kept for later prompts. |
| [query_embedder.py](./query_embedder.py) | `QueryEmbedder`, which assembles the query embeddings of a prompt from the caches. |

## Examples

```python
query_embedder = QueryEmbedder(embed_texts=embed_texts, embed_references=embed_references)
query_embeddings = query_embedder.embed(prompt)
```
