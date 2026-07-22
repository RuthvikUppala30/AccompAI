# Adapters

The per-piece LoRA adapters (~72 MB each) are **not** stored in git. Download them
from this repository's [Releases](../../releases) and unzip them here so the
folder looks like:

```
app/adapters/
├── brahms/
│   ├── adapter_config.json
│   └── adapter_model.safetensors
└── mozart/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

Each adapter is a rank-128 LoRA (alpha 256) over the `music-small-800k`
Anticipatory Music Transformer. See the top-level `README.md` for training
details, or reproduce them with the notebooks in `notebooks/`.
