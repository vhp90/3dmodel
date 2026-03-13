import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trellis2.quantization import export_selective_int8_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a self-contained TRELLIS.2 selective INT8 bundle."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Local checkpoint directory or Hugging Face repo id (for example: microsoft/TRELLIS.2-4B).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for the local bundle.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output).expanduser().resolve()
    manifest = export_selective_int8_bundle(args.source, str(output_dir))
    print(f"Exported bundle to: {output_dir}")
    print(f"Wrote manifest: {output_dir / 'quantization.json'}")
    print(f"Quantized models: {sum(1 for model in manifest['models'].values() if model['quantized'])}")


if __name__ == "__main__":
    main()
