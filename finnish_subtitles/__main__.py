"""Run the Finnish-to-English video subtitle tool."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .captions import build_cues, parse_transcripts, srt_text
from .pipeline import media_duration, model_paths, run_pipeline, write_file


def thread_count(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("threads must be at least one")
    return count


def main():
    parser = argparse.ArgumentParser(description="Create Finnish-over-English subtitles from Finnish speech.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Transcribe, translate, and create subtitles")
    run.add_argument("video", type=Path)
    run.add_argument("--output-dir", type=Path, help="Defaults to the video's directory")
    run.add_argument("--threads", type=thread_count, default=min(8, os.cpu_count() or 1))
    run.add_argument("--overwrite", action="store_true", help="Replace existing output files")

    commands.add_parser("download-models", help="Download and cache the two model snapshots")
    existing = commands.add_parser("subtitles", help="Make subtitles from existing text and timing files")
    existing.add_argument("--finnish", type=Path, required=True)
    existing.add_argument("--english", type=Path, required=True)
    existing.add_argument("--timings", type=Path, required=True)
    existing.add_argument("--output", type=Path, required=True)
    existing.add_argument("--video", type=Path, help="Check subtitle timestamps against this video's duration")
    existing.add_argument("--overwrite", action="store_true", help="Replace an existing SRT file")
    args = parser.parse_args()
    try:
        if args.command == "download-models":
            for folder in model_paths(download=True):
                print(folder)
        elif args.command == "run":
            video = args.video.resolve(strict=True)
            if not video.is_file():
                raise ValueError(f"Expected a video file, got {video}")
            run_pipeline(video, args.output_dir or video.parent, args.threads, args.overwrite)
        else:
            if args.output.exists() and not args.overwrite:
                raise FileExistsError(f"{args.output} exists. Pass --overwrite to replace it.")
            segments = json.loads(args.timings.read_text(encoding="utf-8"))
            passages = parse_transcripts(args.finnish.read_text(encoding="utf-8"),
                                         args.english.read_text(encoding="utf-8"))
            cues = build_cues(segments, passages)
            duration = media_duration(args.video) if args.video else None
            write_file(args.output, srt_text(cues, video_duration=duration))
            print(f"Wrote {len(cues)} bilingual cues to {args.output}")
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
