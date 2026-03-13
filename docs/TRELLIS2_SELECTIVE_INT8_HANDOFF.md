# TRELLIS.2 Selective INT8 Handoff

## Goal

Prepare a repeatable export path that converts **only the shape/material flow models** in TRELLIS.2 into a local **INT8 weight-only** bundle. The actual quantization run is expected to happen later on a rented GPU machine such as **Lightning.ai Studio**.

This repo now contains the code and scripts needed for that export. No real TRELLIS.2 checkpoints were downloaded or quantized during this local preparation pass.

This repo was also intentionally cleaned up. Top-level demos, sample assets, training entrypoints, config collections, and data-prep scaffolding from the original repo were removed because they are not required for the export workflow.

## Why INT8

- The team explicitly decided to stay at **8-bit only**.
- `int8` was chosen over `fp8` because it is the lower-friction path for v1.
- The current implementation uses **TorchAO weight-only INT8 PTQ**.
- There is **no** activation quantization, QAT, FP8, 4-bit, or sub-8-bit path in this repo.

## Architecture Context

TRELLIS.2 is not a single monolithic LLM-style transformer. The relevant split is:

- `sparse_structure_flow_model`: dense transformer over sparse-structure latents
- `shape_slat_flow_model_512` / `shape_slat_flow_model_1024`: sparse transformer flow models for geometry latents
- `tex_slat_flow_model_512` / `tex_slat_flow_model_1024`: sparse transformer flow models for material latents
- sparse VAEs / sparse decoders / O-Voxel / flexible dual-grid / mesh extraction / rendering stack

The export path intentionally quantizes only the **shape/material flow blocks**.

## What Gets Quantized

Only these model families are packed to INT8:

- `shape_slat_flow_model_512`
- `shape_slat_flow_model_1024`
- `tex_slat_flow_model_512`
- `tex_slat_flow_model_1024`

Inside those models, only `blocks.*` linear projections are quantized:

- self-attention projections: `to_qkv`, `to_q`, `to_kv`
- attention output projections: `to_out`
- FFN / MLP linear layers, including `SparseLinear`

## What Stays Full Precision

These are intentionally left untouched:

- `sparse_structure_flow_model`
- `shape_slat_decoder`
- `tex_slat_decoder`
- `sparse_structure_decoder`
- DINO image encoder
- BiRefNet / rembg model
- all sparse-conv backends
- O-Voxel / flexible dual-grid / CuMesh / mesh extraction
- render and postprocess stack

Inside the quantized flow models, these stay full precision:

- `t_embedder`
- AdaLN modulation layers and modulation parameters
- `input_layer`
- `out_layer`
- normalization layers
- RoPE / positional embedding helpers

## Files Added Or Changed

Core export logic:

- [trellis2/quantization.py](/D:/project/trellis.2%20quant/repo_src/trellis2/quantization.py)
- [trellis2/models/__init__.py](/D:/project/trellis.2%20quant/repo_src/trellis2/models/__init__.py)
- [trellis2/pipelines/trellis2_image_to_3d.py](/D:/project/trellis.2%20quant/repo_src/trellis2/pipelines/trellis2_image_to_3d.py)
- [trellis2/pipelines/trellis2_texturing.py](/D:/project/trellis.2%20quant/repo_src/trellis2/pipelines/trellis2_texturing.py)

Operator-facing commands:

- [tools/export_selective_int8_bundle.py](/D:/project/trellis.2%20quant/repo_src/tools/export_selective_int8_bundle.py)
- [tools/lightning_export_selective_int8.sh](/D:/project/trellis.2%20quant/repo_src/tools/lightning_export_selective_int8.sh)

Documentation and regression test:

- [README.md](/D:/project/trellis.2%20quant/repo_src/README.md)
- [tests/test_selective_int8.py](/D:/project/trellis.2%20quant/repo_src/tests/test_selective_int8.py)

## Recommended Lightning.ai Workflow

### 1. Start a fresh studio

Use a Linux GPU machine with enough disk to hold:

- original TRELLIS.2 checkpoint downloads
- DINO + BiRefNet snapshots
- the exported INT8 bundle

### 2. Clone the repo

```bash
git clone --recurse-submodules <your repo url>
cd repo_src
```

If the repo was already cloned without submodules, run:

```bash
git submodule update --init --recursive
```

This matters because `o-voxel/third_party/eigen` is still required by the O-Voxel build path.

### 3. Run the one-command export

```bash
bash tools/lightning_export_selective_int8.sh \
  microsoft/TRELLIS.2-4B \
  /teamspace/studios/this_studio/artifacts/trellis2-int8-bundle
```

This wrapper:

- installs `torchao`, `huggingface_hub`, and `safetensors`
- runs the exporter
- downloads the required TRELLIS checkpoint assets from Hugging Face at export time
- saves the selective INT8 bundle to the output directory

### 4. Expected output

The output directory should contain:

- `pipeline.json`
- `texturing_pipeline.json` if present in the source model repo
- `quantization.json`
- local quantized flow checkpoints as `*.int8.pt`
- copied non-quantized TRELLIS checkpoints as `*.safetensors`

The output bundle preserves the same TRELLIS checkpoint layout under `ckpts/`. Third-party model references such as DINO and BiRefNet are left unchanged in the pipeline config.

## Loading The Exported Bundle

The exported bundle is designed to use the existing API:

```python
from trellis2.pipelines import Trellis2ImageTo3DPipeline

pipeline = Trellis2ImageTo3DPipeline.from_pretrained("/path/to/trellis2-int8-bundle")
```

The model loader now supports remote or local `*.int8.pt` flow checkpoints, so a hosted quantized TRELLIS repo can be loaded by swapping the Hugging Face repo id.

## Validation Checklist

After export, verify:

- `quantization.json` exists
- only the four target flow models are marked quantized
- `sparse_structure_flow_model` remains unquantized
- `image_cond_model.args.model_name` still points to the original DINO repo
- `rembg_model.args.model_name` still points to the original BiRefNet repo

Minimum runtime smoke test after export:

```python
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from PIL import Image

pipeline = Trellis2ImageTo3DPipeline.from_pretrained("/path/to/trellis2-int8-bundle")
pipeline.cuda()
image = Image.open("/path/to/your/test-image.png")
mesh = pipeline.run(image, pipeline_type="512")[0]
```

Recommended manual checks:

- `512` pipeline completes
- `1024_cascade` completes
- `1536_cascade` completes
- GLB export still succeeds
- no empty meshes or NaNs
- no obvious topology loss versus baseline

## Known Notes

- The exporter uses `torch.load(..., weights_only=False)` for local INT8 packages because PyTorch 2.6 defaults to `weights_only=True`, which breaks TorchAO package reloads.
- TorchAO may emit compatibility warnings about C++ extensions on some Torch builds. The current export path was validated locally with Python-only TorchAO state packing and reload.
- This repo does **not** quantize during normal install or inference. Quantization only happens when the export command is run.

## Local Test Coverage

There is one focused regression test module:

```bash
python -m unittest tests.test_selective_int8
```

It does not download any real model weights. It builds a tiny synthetic flow checkpoint, exports a selective INT8 bundle, reloads it through the normal loader path, and checks that only the intended flow block projections were packed. It also covers the remote-load path used after uploading the quantized bundle to Hugging Face.

## Hand-off Summary

If the next team only needs one thing to remember, it is this:

> Run `bash tools/lightning_export_selective_int8.sh microsoft/TRELLIS.2-4B <output_dir>` in Lightning.ai, then validate the exported bundle with a `512` smoke test before handing it off for broader evaluation.
