"""Parity tests: exported ONNX scores vs Transformers pipeline."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from PIL import Image
from tokenizers import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPORT_SCRIPT = PROJECT_ROOT / "scripts" / "export_onnx_model.py"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DEFAULT_MAX_LENGTH = 64


def _load_export_module():
    spec = importlib.util.spec_from_file_location("export_onnx_model", EXPORT_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        if img.mode == "P" and isinstance(img.info.get("transparency"), bytes):
            return img.convert("RGBA").convert("RGB")
        return img.convert("RGB")


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


def _load_preprocessor_config(model_dir: Path) -> dict:
    config_path = model_dir / "preprocessor_config.json"
    with config_path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _preprocess_image(image: Image.Image, config: dict) -> np.ndarray:
    size = config.get("size", {})
    height = int(size.get("height", 224))
    width = int(size.get("width", 224))
    resized = image.resize((width, height), resample=Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32)

    if config.get("do_rescale", True):
        pixels *= float(config.get("rescale_factor", 1.0 / 255.0))

    if config.get("do_normalize", True):
        mean = np.array(config.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
        std = np.array(config.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32)
        pixels = (pixels - mean) / std

    pixels = np.transpose(pixels, (2, 0, 1))
    return np.expand_dims(pixels, axis=0)


def _load_tokenizer_config(model_dir: Path) -> dict:
    config_path = model_dir / "tokenizer_config.json"
    with config_path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _encode_prompts(tokenizer: Tokenizer, prompts: list[str], max_length: int) -> np.ndarray:
    encoded = tokenizer.encode_batch(prompts)
    batch = np.zeros((len(prompts), max_length), dtype=np.int64)
    for row, item in enumerate(encoded):
        ids = item.ids[:max_length]
        batch[row, : len(ids)] = ids
    return batch


def _score_with_onnx(model_dir: Path, image_path: Path, labels: list[str]) -> dict[str, float]:
    session = ort.InferenceSession(
        str(model_dir / "model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    preprocessor = _load_preprocessor_config(model_dir)
    tokenizer_config = _load_tokenizer_config(model_dir)
    prompt_template = tokenizer_config["prompt_template"]
    prompts = [prompt_template.format(label=label) for label in labels]

    pixel_values = _preprocess_image(_load_rgb_image(image_path), preprocessor)
    input_ids = _encode_prompts(tokenizer, prompts, DEFAULT_MAX_LENGTH)

    outputs = session.run(None, {"pixel_values": pixel_values, "input_ids": input_ids})
    output_meta = {item.name: index for index, item in enumerate(session.get_outputs())}
    logits = outputs[output_meta["logits_per_image"]]

    return {
        label: _sigmoid(float(logits[0, index]))
        for index, label in enumerate(labels)
    }


@pytest.mark.integration
def test_onnx_scores_match_transformers_pipeline(tmp_path: Path):
    pytest.importorskip("optimum")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from transformers import pipeline

    export_module = _load_export_module()
    export_module.export_onnx_model(tmp_path)

    fixture = FIXTURES_DIR / "sample.png"
    labels = ["cat", "dog"]
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    torch_pipe = pipeline(
        task="zero-shot-image-classification",
        model=export_module.DEFAULT_MODEL,
        device=-1,
        model_kwargs={"cache_dir": str(cache_dir)},
    )
    torch_results = {
        item["label"]: float(item["score"])
        for item in torch_pipe(_load_rgb_image(fixture), candidate_labels=labels)
    }

    onnx_scores = _score_with_onnx(tmp_path, fixture, labels)

    for label, score in torch_results.items():
        assert onnx_scores[label] == pytest.approx(score, abs=1e-3)
