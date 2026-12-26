"""Fine-tune Whisper on German Common Voice, Apple Silicon (MLX-tune).

Runs on a 16GB MacBook Air M2 with LoRA (batch=1, grad accum) on Whisper small.

Usage:
    uv run --extra train python -m local_german_stt.train --max-steps 500
    uv run --extra train python -m local_german_stt.train --eval

Requires: uv sync --extra train (installs mlx-tune[audio])
Dataset:  mozilla-foundation/common_voice_16_0, config "de", split "train"
          (hundreds of validated German hours, CC-0)
"""

from __future__ import annotations

import argparse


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

    split = f"train[:{args.num_samples}]"
    print("Loading Common Voice de, split:", split)
    dataset = load_dataset(
        "mozilla-foundation/common_voice_16_0", "de", split=split,
        trust_remote_code=True,
    )
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    print("Dataset samples:", len(dataset))

    collator = STTDataCollator(
        model=model,
        processor=processor,
        language="de",
        task="transcribe",
        audio_column="audio",
        text_column="sentence",
    )

    train_data = [dataset[i] for i in range(len(dataset))]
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
        test = load_dataset(
            "mozilla-foundation/common_voice_16_0", "de", split="test[:100]",
            trust_remote_code=True,
        )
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
