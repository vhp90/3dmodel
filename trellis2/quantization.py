from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import torch
import torch.nn as nn

from .modules.sparse.linear import SparseLinear


INT8_CHECKPOINT_SUFFIX = ".int8.pt"
INT8_FORMAT = "trellis2-selective-int8-weight-only"
INT8_FORMAT_VERSION = 1
QUANTIZED_MODEL_KEYS = {
    "shape_slat_flow_model_512",
    "shape_slat_flow_model_1024",
    "tex_slat_flow_model_512",
    "tex_slat_flow_model_1024",
}
ATTN_LINEAR_NAMES = {"to_qkv", "to_q", "to_kv", "to_out"}


def _import_torchao():
    try:
        import torchao
        from torchao.quantization import Int8WeightOnlyConfig, quantize_
    except ImportError as exc:
        raise ImportError(
            "Selective INT8 export/load requires torchao. Install it with `pip install torchao`."
        ) from exc
    return torchao, Int8WeightOnlyConfig, quantize_


def is_int8_checkpoint(path: str) -> bool:
    return os.path.exists(f"{path}.json") and os.path.exists(f"{path}{INT8_CHECKPOINT_SUFFIX}")


def get_selective_int8_module_names(model: nn.Module) -> list[str]:
    target_names: list[str] = []
    for name, module in model.named_modules():
        if not name.startswith("blocks."):
            continue
        if not isinstance(module, (nn.Linear, SparseLinear)):
            continue
        leaf_name = name.rsplit(".", 1)[-1]
        if leaf_name in ATTN_LINEAR_NAMES or ".mlp.mlp." in name:
            target_names.append(name)
    return sorted(set(target_names))


def _filter_named_linear_modules(target_names: set[str]):
    return lambda module, fqn: fqn in target_names and isinstance(module, (nn.Linear, SparseLinear))


def quantize_model_int8_inplace(model: nn.Module, module_names: Optional[Iterable[str]] = None) -> list[str]:
    _, Int8WeightOnlyConfig, quantize_ = _import_torchao()
    target_names = sorted(set(module_names or get_selective_int8_module_names(model)))
    if not target_names:
        return []
    quantize_(
        model,
        Int8WeightOnlyConfig(version=2, set_inductor_config=False),
        filter_fn=_filter_named_linear_modules(set(target_names)),
    )
    return target_names


def build_int8_checkpoint_package(model: nn.Module, module_names: Optional[Iterable[str]] = None) -> dict[str, Any]:
    torchao, _, _ = _import_torchao()
    quantized_fqns = quantize_model_int8_inplace(model, module_names)
    return {
        "format": INT8_FORMAT,
        "format_version": INT8_FORMAT_VERSION,
        "torch_version": torch.__version__,
        "torchao_version": getattr(torchao, "__version__", "unknown"),
        "quantization": {
            "scheme": "int8_weight_only",
            "granularity": "per_row",
            "version": 2,
        },
        "quantized_fqns": quantized_fqns,
        "state_dict": model.state_dict(),
    }


def load_int8_checkpoint_package(model: nn.Module, checkpoint_path: str, *, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    package = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if not isinstance(package, dict) or package.get("format") != INT8_FORMAT:
        raise ValueError(f"Unsupported quantized checkpoint format in {checkpoint_path}")
    quantized_fqns = package.get("quantized_fqns", [])
    quantize_model_int8_inplace(model, quantized_fqns)
    model.load_state_dict(package["state_dict"], strict=False)
    return package


@dataclass(frozen=True)
class ResolvedArtifact:
    source_kind: str
    source_root: str
    relative_path: str

    def materialize(self) -> str:
        if self.source_kind == "local":
            return str(Path(self.source_root) / self.relative_path)

        from huggingface_hub import hf_hub_download

        return hf_hub_download(self.source_root, self.relative_path)


def _is_local_source(source: str) -> bool:
    return os.path.isdir(source)


def _materialize_source_file(source: str, relative_path: str) -> str:
    if _is_local_source(source):
        path = Path(source) / relative_path
        if not path.exists():
            raise FileNotFoundError(path)
        return str(path)

    from huggingface_hub import hf_hub_download

    return hf_hub_download(source, relative_path)


def _source_has_file(source: str, relative_path: str) -> bool:
    try:
        _materialize_source_file(source, relative_path)
        return True
    except Exception:
        return False


def _normalize_model_ref(model_ref: str) -> str:
    return model_ref.replace("\\", "/")


def _resolve_model_artifact(source: str, model_ref: str, suffix: str) -> ResolvedArtifact:
    normalized_ref = _normalize_model_ref(model_ref)

    if os.path.isabs(model_ref):
        full_path = Path(f"{model_ref}{suffix}")
        if not full_path.exists():
            raise FileNotFoundError(full_path)
        return ResolvedArtifact("local", "", f"{model_ref}{suffix}")

    if normalized_ref.count("/") >= 2 and not normalized_ref.startswith("ckpts/"):
        parts = normalized_ref.split("/")
        repo_id = "/".join(parts[:2])
        relative_path = "/".join(parts[2:]) + suffix
        return ResolvedArtifact("hub", repo_id, relative_path)

    return ResolvedArtifact(
        "local" if _is_local_source(source) else "hub",
        source,
        f"{normalized_ref}{suffix}",
    )


def _output_prefix_for_model_ref(model_ref: str) -> str:
    normalized_ref = _normalize_model_ref(model_ref)
    if os.path.isabs(model_ref):
        stem = Path(model_ref).stem
        return f"vendor/local/{stem}"
    if normalized_ref.count("/") >= 2 and not normalized_ref.startswith("ckpts/"):
        parts = normalized_ref.split("/")
        repo_id = "/".join(parts[:2])
        relative_path = "/".join(parts[2:])
        return f"vendor/{repo_id}/{relative_path}"
    return normalized_ref


def _load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: str, payload: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _copy_file(artifact: ResolvedArtifact, destination: str) -> None:
    source_path = artifact.materialize()
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, destination)


def export_selective_int8_bundle(source: str, output_dir: str) -> dict[str, Any]:
    from . import models

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    pipeline_files = ["pipeline.json"]
    if _source_has_file(source, "texturing_pipeline.json"):
        pipeline_files.append("texturing_pipeline.json")

    manifest: dict[str, Any] = {
        "format": INT8_FORMAT,
        "format_version": INT8_FORMAT_VERSION,
        "source": source,
        "pipelines": [],
        "models": {},
    }
    exported_models: dict[str, dict[str, Any]] = {}

    for pipeline_file in pipeline_files:
        pipeline_config_path = _materialize_source_file(source, pipeline_file)
        pipeline_config = _load_json(pipeline_config_path)
        pipeline_args = pipeline_config["args"]

        for model_key, model_ref in list(pipeline_args["models"].items()):
            output_prefix = _output_prefix_for_model_ref(model_ref)
            pipeline_args["models"][model_key] = output_prefix

            if output_prefix in exported_models:
                continue

            config_artifact = _resolve_model_artifact(source, model_ref, ".json")
            config_payload = _load_json(config_artifact.materialize())
            config_destination = output_root / f"{output_prefix}.json"
            _write_json(str(config_destination), config_payload)

            if model_key in QUANTIZED_MODEL_KEYS:
                source_prefix = config_artifact.relative_path[:-5]
                if config_artifact.source_kind == "local":
                    source_prefix = str(Path(config_artifact.source_root) / source_prefix)
                else:
                    source_prefix = f"{config_artifact.source_root}/{source_prefix}"
                model = models.from_pretrained(source_prefix)
                package = build_int8_checkpoint_package(model)
                int8_destination = output_root / f"{output_prefix}{INT8_CHECKPOINT_SUFFIX}"
                torch.save(package, int8_destination)
                exported_models[output_prefix] = {
                    "quantized": True,
                    "checkpoint": str(int8_destination.relative_to(output_root)).replace("\\", "/"),
                    "config": str(config_destination.relative_to(output_root)).replace("\\", "/"),
                    "quantized_fqns": package["quantized_fqns"],
                    "model_key": model_key,
                }
            else:
                weights_artifact = _resolve_model_artifact(source, model_ref, ".safetensors")
                weights_destination = output_root / f"{output_prefix}.safetensors"
                _copy_file(weights_artifact, str(weights_destination))
                exported_models[output_prefix] = {
                    "quantized": False,
                    "checkpoint": str(weights_destination.relative_to(output_root)).replace("\\", "/"),
                    "config": str(config_destination.relative_to(output_root)).replace("\\", "/"),
                    "model_key": model_key,
                }

        pipeline_destination = output_root / pipeline_file
        _write_json(str(pipeline_destination), pipeline_config)
        manifest["pipelines"].append(pipeline_file)

    manifest["models"] = exported_models
    _write_json(str(output_root / "quantization.json"), manifest)
    return manifest
