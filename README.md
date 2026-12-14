# Finnish and English video subtitles

Create a Finnish transcript from the audio, translate it to English, and write a UTF-8 SubRip file with Finnish above English. Whisper large-v3-turbo and NLLB-200 run locally on the CPU. The model downloads require about 3 GB of disk space. Transcription can take a while for long videos.

## Setup

This project uses Bash, Python 3.10 or later, and FFmpeg with `ffprobe`. On Ubuntu or Debian, install missing system packages with `sudo apt install python3 python3-venv ffmpeg`.

```bash
./setup.sh
```

Setup creates `.venv`, installs the requirements, and downloads both model snapshots into the Hugging Face cache. Use `./download-models.sh` to retry an interrupted model download. Set `PYTHON` before setup to use a specific Python executable.

## Create subtitles

```bash
./run.sh "my video.mp4"
```

The output goes beside the video unless you pass `--output-dir`. For `my video.mp4`, the tool writes `my video.fi.txt`, `my video.en.txt`, `my video.timings.json`, and `my video.srt`. Use `--threads` to set the CPU thread count. Existing output files are protected by default. Use a fresh output directory or pass `--overwrite` to resume a run that already wrote some outputs. Completed transcription sections are cached and reused.

Open the video in VLC with the matching SRT in the same folder. You can also load the SRT through **Subtitle → Add Subtitle File**. Finnish appears above the English translation in each cue. The timing within long speech segments is estimated from word positions. Review names and technical terms in the automated text if accuracy matters.

## Rebuild subtitles from existing output

```bash
.venv/bin/python -m finnish_subtitles subtitles \
  --finnish "my video.fi.txt" --english "my video.en.txt" \
  --timings "my video.timings.json" --video "my video.mp4" \
  --output "my video.srt" --overwrite
```

Rebuilding reads the existing text and timestamps. If you edit the English, keep the timestamp labels. Finnish timing is tied to the original words, so the Finnish text must match the timing file.
