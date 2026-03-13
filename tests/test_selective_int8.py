import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from safetensors.torch import save_file

from trellis2 import models
from trellis2.quantization import build_int8_checkpoint_package, export_selective_int8_bundle


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


class SelectiveInt8ExportTest(unittest.TestCase):
    def test_export_and_reload_quantized_flow_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as output_dir:
            source_root = Path(source_dir)
            output_root = Path(output_dir)

            flow_prefix = source_root / "ckpts" / "shape_flow"
            flow_model = models.SLatFlowModel(
                resolution=8,
                in_channels=4,
                model_channels=16,
                cond_channels=8,
                out_channels=4,
                num_blocks=2,
                num_heads=4,
                mlp_ratio=2.0,
                pe_mode="ape",
                dtype="float32",
                share_mod=True,
            )
            _write_json(flow_prefix.with_suffix(".json"), {
                "name": "SLatFlowModel",
                "args": {
                    "resolution": 8,
                    "in_channels": 4,
                    "model_channels": 16,
                    "cond_channels": 8,
                    "out_channels": 4,
                    "num_blocks": 2,
                    "num_heads": 4,
                    "mlp_ratio": 2.0,
                    "pe_mode": "ape",
                    "dtype": "float32",
                    "share_mod": True,
                },
            })
            save_file(flow_model.state_dict(), str(flow_prefix.with_suffix(".safetensors")))

            decoder_prefix = source_root / "ckpts" / "shape_decoder"
            decoder_model = models.SparseStructureDecoder(
                out_channels=4,
                latent_channels=2,
                num_res_blocks=1,
                channels=[8, 16],
                use_fp16=False,
            )
            _write_json(decoder_prefix.with_suffix(".json"), {
                "name": "SparseStructureDecoder",
                "args": {
                    "out_channels": 4,
                    "latent_channels": 2,
                    "num_res_blocks": 1,
                    "channels": [8, 16],
                    "use_fp16": False,
                },
            })
            save_file(decoder_model.state_dict(), str(decoder_prefix.with_suffix(".safetensors")))

            _write_json(source_root / "pipeline.json", {
                "name": "Trellis2ImageTo3DPipeline",
                "args": {
                    "models": {
                        "shape_slat_flow_model_512": "ckpts/shape_flow",
                        "shape_slat_decoder": "ckpts/shape_decoder",
                    },
                    "image_cond_model": {
                        "name": "DinoV3FeatureExtractor",
                        "args": {
                            "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
                        },
                    },
                    "rembg_model": {
                        "name": "BiRefNet",
                        "args": {
                            "model_name": "briaai/RMBG-2.0",
                        },
                    },
                },
            })

            manifest = export_selective_int8_bundle(str(source_root), str(output_root))
            self.assertTrue((output_root / "quantization.json").exists())
            self.assertTrue((output_root / "ckpts" / "shape_flow.int8.pt").exists())
            self.assertTrue((output_root / "ckpts" / "shape_decoder.safetensors").exists())
            self.assertTrue(manifest["models"]["ckpts/shape_flow"]["quantized"])
            self.assertFalse(manifest["models"]["ckpts/shape_decoder"]["quantized"])

            exported_pipeline = json.loads((output_root / "pipeline.json").read_text(encoding="utf-8"))
            self.assertEqual(
                exported_pipeline["args"]["image_cond_model"]["args"]["model_name"],
                "facebook/dinov3-vitl16-pretrain-lvd1689m",
            )
            self.assertEqual(
                exported_pipeline["args"]["rembg_model"]["args"]["model_name"],
                "briaai/RMBG-2.0",
            )

            reloaded = models.from_pretrained(str(output_root / "ckpts" / "shape_flow"))
            self.assertIn("Int8", type(reloaded.blocks[0].self_attn.to_qkv.weight).__name__)
            self.assertIn("Int8", type(reloaded.blocks[0].cross_attn.to_q.weight).__name__)
            self.assertIn("Int8", type(reloaded.blocks[0].mlp.mlp[0].weight).__name__)
            self.assertNotIn("Int8", type(reloaded.input_layer.weight).__name__)
            self.assertNotIn("Int8", type(reloaded.out_layer.weight).__name__)
            self.assertNotIn("Int8", type(reloaded.t_embedder.mlp[0].weight).__name__)

    def test_remote_loader_prefers_int8_checkpoint_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            flow_prefix = root / "shape_flow"
            flow_model = models.SLatFlowModel(
                resolution=8,
                in_channels=4,
                model_channels=16,
                cond_channels=8,
                out_channels=4,
                num_blocks=2,
                num_heads=4,
                mlp_ratio=2.0,
                pe_mode="ape",
                dtype="float32",
                share_mod=True,
            )
            _write_json(flow_prefix.with_suffix(".json"), {
                "name": "SLatFlowModel",
                "args": {
                    "resolution": 8,
                    "in_channels": 4,
                    "model_channels": 16,
                    "cond_channels": 8,
                    "out_channels": 4,
                    "num_blocks": 2,
                    "num_heads": 4,
                    "mlp_ratio": 2.0,
                    "pe_mode": "ape",
                    "dtype": "float32",
                    "share_mod": True,
                },
            })
            package = build_int8_checkpoint_package(flow_model)
            import torch
            torch.save(package, flow_prefix.with_suffix(".int8.pt"))

            def fake_hf_hub_download(repo_id: str, filename: str) -> str:
                if filename.endswith(".json"):
                    return str(flow_prefix.with_suffix(".json"))
                if filename.endswith(".int8.pt"):
                    return str(flow_prefix.with_suffix(".int8.pt"))
                raise FileNotFoundError(filename)

            with mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_hf_hub_download):
                reloaded = models.from_pretrained("owner/repo/ckpts/shape_flow")

            self.assertIn("Int8", type(reloaded.blocks[0].self_attn.to_qkv.weight).__name__)


if __name__ == "__main__":
    unittest.main()
