"""CLI entry point: ``local-german-stt transcribe <file>``

Usage
-----
    local-german-stt transcribe audio.wav
"""

from __future__ import annotations

import argparse
import sys

from .asr import transcribe
from .redact import redact_text


def _run_transcribe(filepath: str) -> None:
    """Transcribe and redact a single audio file."""
    result = transcribe(filepath)
    redacted = redact_text(result.text)

    print(f"Text:       {result.text}")
    print(f"Redacted:   {redacted['redacted_text']}")
    print(f"Entities:   {redacted['entities']}")
    print(f"Duration:   {result.duration_s:.2f} s")
    print(f"ASR time:   {result.asr_s:.2f} s")
    print(f"RTF:        {result.rtf:.3f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="local-german-stt",
        description="Self-hosted German speech-to-text with PII redaction",
    )
    sub = parser.add_subparsers(dest="command")

    p_transcribe = sub.add_parser(
        "transcribe", help="Transcribe and redact a single audio file"
    )
    p_transcribe.add_argument("file", help="Path to audio file (.wav, .mp3, .m4a, .flac)")

    args = parser.parse_args(argv)

    if args.command == "transcribe":
        _run_transcribe(args.file)
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()

