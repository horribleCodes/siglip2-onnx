#!/usr/bin/env python3
"""Export SigLIP2 to ONNX for maintainer republishing.

Uses Hugging Face Optimum to export ``google/siglip2-base-patch16-224`` for
zero-shot image classification. Output includes ``model.onnx`` plus tokenizer
and preprocessor files needed at runtime.

Republish flow:

1. ``python scripts/export_onnx_model.py --output ./bundle``
2. Upload the bundle to ``horrible/siglip2-base-patch16-224`` on Hugging Face.

Example::

    python scripts/export_onnx_model.py --output ./bundle
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_MODEL = "google/siglip2-base-patch16-224"
DEFAULT_TASK = "zero-shot-image-classification"
DEFAULT_OPSET = 18
DEFAULT_PROMPT_TEMPLATE = "This is a photo of {label}."
PROMPT_TEMPLATE_FILE = "prompt_template.jinja"

EXPECTED_INPUTS = ("pixel_values", "input_ids")
EXPECTED_OUTPUTS = ("logits_per_image",)
README_TEMPLATE = Path("docs") / "README_TEMPLATE.md"


def export_onnx_model(
    output_dir: Path,
    *,
    model_name: str = DEFAULT_MODEL,
    task: str = DEFAULT_TASK,
    opset: int = DEFAULT_OPSET,
) -> Path:
    """Export *model_name* to ONNX under *output_dir*; return path to model.onnx."""
    from optimum.exporters.onnx import main_export

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    main_export(
        model_name_or_path=model_name,
        output=str(output_dir),
        task=task,
        opset=opset,
    )

    model_path = output_dir / "model.onnx"
    if not model_path.is_file():
        onnx_files = sorted(output_dir.glob("*.onnx"))
        if len(onnx_files) == 1:
            model_path = onnx_files[0]
        else:
            raise FileNotFoundError(
                f"Expected model.onnx under {output_dir}, found: {onnx_files}"
            )

    configure_prompt_template(output_dir)
    return model_path


def format_prompt(label: str, template: str = DEFAULT_PROMPT_TEMPLATE) -> str:
    """Format a candidate label with the bundle's zero-shot prompt template."""
    return template.format(label=label)


def configure_prompt_template(output_dir: Path) -> None:
    """Replace inherited Gemma chat templates with a SigLIP2 zero-shot prompt template."""
    output_dir = output_dir.resolve()
    tokenizer_config_path = output_dir / "tokenizer_config.json"
    if not tokenizer_config_path.is_file():
        return

    chat_template_path = output_dir / "chat_template.jinja"
    if chat_template_path.is_file():
        chat_template_path.unlink()

    with tokenizer_config_path.open(encoding="utf-8") as fh:
        tokenizer_config = json.load(fh)

    tokenizer_config.pop("chat_template", None)
    tokenizer_config["prompt_template"] = DEFAULT_PROMPT_TEMPLATE

    with tokenizer_config_path.open("w", encoding="utf-8") as fh:
        json.dump(tokenizer_config, fh, indent=2)
        fh.write("\n")

    (output_dir / PROMPT_TEMPLATE_FILE).write_text(
        "This is a photo of {{ label }}.\n",
        encoding="utf-8",
    )


def copy_readme(
    output_dir: Path,
    *,
    model_name: str,
    task: str,
) -> None:
    template_path = Path(__file__).resolve().parents[1] / README_TEMPLATE
    output_readme_path = output_dir / "README.md"
    readme_content = template_path.read_text(encoding="utf-8")
    readme_content = readme_content.replace("{{ model_name }}", model_name)
    readme_content = readme_content.replace("{{ task }}", task)
    output_readme_path.write_text(readme_content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Hugging Face model repo id",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory to write ONNX export artifacts",
    )
    parser.add_argument(
        "--task",
        default=DEFAULT_TASK,
        help="Optimum export task",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=DEFAULT_OPSET,
        help="ONNX opset version",
    )
    args = parser.parse_args()

    model_path = export_onnx_model(
        args.output,
        model_name=args.model,
        task=args.task,
        opset=args.opset,
    )
    copy_readme(args.output, model_name=args.model, task=args.task)
    print(f"Exported ONNX model: {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
