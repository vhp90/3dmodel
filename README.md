# TRELLIS.2 Selective INT8 Export Repo

This repo is a **stripped-down working fork** of TRELLIS.2 prepared for one job:

- export a **risk-minimized selective INT8** TRELLIS.2 bundle
- keep the original model structure intact
- leave third-party models such as **DINO** and **BiRefNet/rembg** untouched
- produce an output folder that can be uploaded to Hugging Face

The actual quantization/export run is expected to happen on a GPU machine such as **Lightning.ai Studio**.

## Clone Requirement

This repo includes one required git submodule:

- `o-voxel/third_party/eigen`

Clone it with submodules enabled:

```sh
git clone --recurse-submodules <your repo url>
```

If the repo was already cloned without submodules, run:

```sh
git submodule update --init --recursive
```

## What This Repo Quantizes

Only these TRELLIS.2 model families are quantized:

- `shape_slat_flow_model_512`
- `shape_slat_flow_model_1024`
- `tex_slat_flow_model_512`
- `tex_slat_flow_model_1024`

Only selected `blocks.*` linear projections inside those models are packed to INT8.

## What This Repo Does Not Quantize

These remain in original precision:

- `sparse_structure_flow_model`
- `shape_slat_decoder`
- `tex_slat_decoder`
- `sparse_structure_decoder`
- DINO image encoder
- BiRefNet / rembg model
- sparse VAE logic
- sparse/custom convolution backends
- O-Voxel / flexible dual-grid / mesh extraction / rendering stack

This is intentional. The goal is a **lower-memory model with minimal behavior change**, not aggressive compression.

## Export Command

Recommended Lightning command:

```sh
bash tools/lightning_export_selective_int8.sh \
  microsoft/TRELLIS.2-4B \
  ./trellis2-int8-bundle
```

Direct Python entrypoint:

```sh
python tools/export_selective_int8_bundle.py \
  --source microsoft/TRELLIS.2-4B \
  --output ./trellis2-int8-bundle
```

## Output

The export writes a local bundle directory containing:

- `pipeline.json`
- `texturing_pipeline.json` when present upstream
- `quantization.json`
- quantized TRELLIS flow checkpoints as `*.int8.pt`
- non-quantized TRELLIS checkpoints as `*.safetensors`

Third-party model references stay unchanged in the pipeline config. DINO and BiRefNet are **not** bundled or quantized.

## Compatibility

The loader in this repo supports both local and hosted `*.int8.pt` TRELLIS flow checkpoints.

That means:

- if users load the quantized model with **this repo/fork**, they can switch to the quantized model by changing the Hugging Face repo id
- if users stay on the **unmodified upstream TRELLIS.2 source code**, upstream will not understand the new INT8 checkpoint format

## Repo Scope

This repo was intentionally cleaned up to keep only the parts needed for:

- selective INT8 export
- model loading compatibility
- handoff documentation
- focused local regression tests

Top-level demos, sample assets, and training/data-prep scaffolding from the original repo were removed because they are not needed for the export workflow.

## Handoff

The main handoff document is:

- [docs/TRELLIS2_SELECTIVE_INT8_HANDOFF.md](docs/TRELLIS2_SELECTIVE_INT8_HANDOFF.md)

That document contains:

- architecture context
- exact quantization scope
- Lightning workflow
- validation checklist
- known limitations
- test coverage

## License

This repo continues to use the original TRELLIS.2 MIT license:

- [LICENSE](LICENSE)
