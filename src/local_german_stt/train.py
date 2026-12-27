"""Fine-tune Whisper on German Common Voice, Apple Silicon (MLX-tune).

Runs on a 16GB MacBook Air M2 with LoRA (batch=1, grad accum) on Whisper small.

Usage:
    uv run --extra train python -m local_german_stt.train --max-steps 500
    uv run --extra train python -m local_german_stt.train --eval

Requires: uv sync --extra train (installs mlx-tune[audio])
Dataset:  fixie-ai/common_voice_17_0, config "de", split "train" (unofficial CC0
          mirror of Common Voice; sampled for numbers/PII and native accents)
"""

from __future__ import annotations

import argparse
import re

from .redact import redact

DATASET = "fixie-ai/common_voice_17_0"
# accent is free text (73 values in CV17 de), so match German-speaking regions by name
NATIVE_ACCENT = re.compile(
    r"deutschland|österreich|schweiz|bundesdeutsch|hochdeutsch|liechtenstein|südtirol",
    re.IGNORECASE,
)
NUMBER = re.compile(r"\d")
NON_NATIVE_SHARE = 0.1  # max share of non-native accents in the selected sample
# shortcut: scanning a streaming split decodes audio per row, so cap the scan
MAX_SCAN_FACTOR = 20


def _accent_tier(row: dict) -> int:
    """0 = native German accent, 1 = no accent given, 2 = non-native."""
    accent = row.get("accent") or ""
    if not accent:
        return 1
    return 0 if NATIVE_ACCENT.search(accent) else 2


def select_samples(rows, num_samples: int) -> list[dict]:
    """Pick ``num_samples`` Common Voice de rows from a stream.

    Validated clips only (``up_votes > down_votes``) whose sentence has a digit or
    a PII match, so there is something to redact. Native German accents fill the
    sample, then unknown accent, plus at most ``NON_NATIVE_SHARE`` non-native.
    """
    non_native_quota = int(num_samples * NON_NATIVE_SHARE)
    native: list[dict] = []
    unknown: list[dict] = []
    non_native: list[dict] = []

    for i, row in enumerate(rows):
        if i >= num_samples * MAX_SCAN_FACTOR:
            break
        if row["up_votes"] <= row["down_votes"]:
            continue
        sentence = row["sentence"]
        if not (NUMBER.search(sentence) or redact(sentence)[1]):
            continue
        tier = _accent_tier(row)
        if tier == 2:
            if len(non_native) < non_native_quota:
                non_native.append(row)
        elif len(native) + len(unknown) < num_samples:
            (native if tier == 0 else unknown).append(row)
        if len(native) + len(unknown) >= num_samples:
            break

    picked = (native + unknown)[: num_samples - len(non_native)]
    return picked + non_native


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="small", choices=["tiny", "base", "small", "medium"],
        help="Whisper checkpoint size (default: small)",
    )
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--output-dir", default="./models/whisper-de")
    parser.add_argument(
        "--eval", action="store_true", help="Skip training and evaluate on the test split"
    )
    parser.add_argument(
        "--num-samples", type=int, default=2000,
        help="Training samples to use from Common Voice de train split",
    )
    args = parser.parse_args()

    from mlx_tune import FastSTTModel, STTDataCollator, STTSFTConfig, STTSFTTrainer

    print("Loading model:", args.model)
    model, processor = FastSTTModel.from_pretrained(f"mlx-community/whisper-{args.model}")

    model = FastSTTModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_r,
        target_modules=["query", "key", "value", "out"],
        finetune_encoder=True,
        finetune_decoder=True,
    )

    from datasets import Audio, load_dataset

    print("Selecting Common Voice de samples from", DATASET)
    stream = load_dataset(DATASET, "de", split="train", streaming=True)
    stream = stream.cast_column("audio", Audio(sampling_rate=16000))
    train_data = select_samples(stream, args.num_samples)
    print("Dataset samples:", len(train_data))

    collator = STTDataCollator(
        model=model,
        processor=processor,
        language="de",
        task="transcribe",
        audio_column="audio",
        text_column="sentence",
    )

    trainer = STTSFTTrainer(
        model=model,
        processor=processor,
        data_collator=collator,
        train_dataset=train_data,
        args=STTSFTConfig(
            output_dir=args.output_dir,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=args.learning_rate,
            max_steps=args.max_steps,
            warmup_steps=5,
            logging_steps=10,
            weight_decay=0.01,
            language="de",
            sample_rate=16000,
        ),
    )

    if args.eval:
        test = load_dataset(DATASET, "de", split="test[:100]")
        test = test.cast_column("audio", Audio(sampling_rate=16000))
        FastSTTModel.for_inference(model)
        from jiwer import wer
        hyps, refs = [], []
        for s in test:
            h = model.transcribe(s["audio"]["array"], language="de")
            hyps.append(h)
            refs.append(s["sentence"])
        score = wer(refs, hyps)
        print(f"WER on 100 test samples: {score:.4f}")
        return

    result = trainer.train()
    print(f"\nFinal loss: {result.metrics['train_loss']:.4f}")

    model.save_pretrained(f"{args.output_dir}/final_adapter")
    print("Adapters saved to", f"{args.output_dir}/final_adapter")


if __name__ == "__main__":
    main()
