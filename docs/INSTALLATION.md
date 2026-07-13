# Installation

The verified training container uses Ubuntu, Python 3.10, PyTorch 2.5.0,
CUDA 12.4, spconv 2.3.8, and an RTX 4090. `torch.cuda.is_available()` returns
`True` in that environment. Native Windows execution is not a supported
training environment for this sparse-CUDA stack.

## 1. Create the environment

```bash
conda env create -f environment.yml
conda activate bls-oacnns
```

Alternatively, create a Python 3.10 environment and install the CUDA-matched
PyTorch build from the official PyTorch channel.

## 2. Install CUDA extensions

The wheel suffix must match PyTorch's CUDA build, not merely the system driver.
For the reference `torch==2.5.0+cu124` environment:

```bash
pip install pyg_lib torch_scatter torch_sparse torch_cluster \
  -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
pip install spconv-cu124==2.3.8
```

If a referenced wheel is no longer hosted, use the matching command from the
official PyTorch Geometric installation matrix. Do not mix `cu118` extension
wheels with a `cu124` PyTorch installation.

## 3. Install BLS-OACNNs

```bash
pip install -r requirements.txt
pip install -e .
```

`requirements-full.txt` is a cleaned snapshot of the primary packages in the
original experiment environment. It is a record, not the default installation
file; CUDA-local-version wheels still require the matching PyG wheel index.

## 4. Verify imports

```bash
python - <<'PY'
import torch
import spconv
import spconv.pytorch as spconv_torch
import torch_geometric
import torch_scatter
import torch_cluster
import pointcept

print("torch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("spconv:", spconv.__version__)
print("spconv PyTorch module:", spconv_torch.__name__)
PY
```

Then run the lightweight tests:

```bash
pytest -q tests/test_bls_block.py
```
