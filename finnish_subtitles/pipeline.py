"""Prepare the models and run Finnish speech recognition, then translation."""

import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path

from .captions import SENTENCE_END, build_cues, srt_text, transcript_text

ASR_REPO = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
ASR_REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
TRANSLATION_REPO = "JustFrederik/nllb-200-1.3B-ct2-int8"
TRANSLATION_REVISION = "1bc38c391686836b5f0e4a7baaecafd58659a881"
RATE = 16000
SECTION_SECONDS = 300
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÄÖÅ0-9])")


def model_paths(download=False):
    from huggingface_hub import snapshot_download

    return [
        Path(snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt", "*.bin", "*.model"],
                               local_files_only=not download))
        for repo, revision in ((ASR_REPO, ASR_REVISION), (TRANSLATION_REPO, TRANSLATION_REVISION))
    ]


def write_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as pending:
        temp_path = Path(pending.name)
        try:
            pending.write(content)
            pending.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def media_duration(video):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(video)],
            check=True, capture_output=True, text=True,
        )
        return float(result.stdout.strip())
    except (ValueError, subprocess.CalledProcessError) as error:
        raise ValueError(f"Unable to read the duration of {video}") from error


def audio_samples(wav, start, end):
    import numpy as np

    wav.setpos(start)
    return np.frombuffer(wav.readframes(end - start), dtype="<i2").astype(np.float32) / 32768


def section_boundaries(wav):
    import numpy as np

    cuts = [0]
    for center in range(SECTION_SECONDS * RATE, wav.getnframes() - 6 * RATE, SECTION_SECONDS * RATE):
        half_window = 4 * RATE
        frame = RATE // 4
        audio = audio_samples(wav, center - half_window, center + half_window)
        energy = np.mean(np.square(audio.reshape(-1, frame)), axis=1)
        cuts.append(center - half_window + int(energy.argmin()) * frame + frame // 2)
    return [*cuts, wav.getnframes()]


def transcribe(video, model, threads, cache):
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    completed = cache / "transcribed.json"
    if completed.is_file():
        segments = json.loads(completed.read_text(encoding="utf-8"))
        if segments:
            print("Using the cached Finnish transcription.", flush=True)
            return segments

    with tempfile.TemporaryDirectory(prefix="finnish-subtitles-") as directory:
        audio_file = Path(directory) / "audio.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-map", "0:a:0",
                        "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(audio_file)], check=True)
        recognizer = BatchedInferencePipeline(
            WhisperModel(str(model), device="cpu", compute_type="int8", cpu_threads=threads)
        )
        segments = []
        with wave.open(str(audio_file), "rb") as wav:
            cuts = section_boundaries(wav)
            for index, (first, last) in enumerate(zip(cuts, cuts[1:]), 1):
                checkpoint = cache / f"part-{index:04}.json"
                if checkpoint.is_file():
                    segments.extend(json.loads(checkpoint.read_text(encoding="utf-8")))
                    continue
                audio = audio_samples(wav, first, last)
                recognized, _ = recognizer.transcribe(
                    audio, language="fi", task="transcribe", batch_size=6, beam_size=3,
                    without_timestamps=False, vad_filter=True,
                    vad_parameters={"threshold": 0.4, "min_silence_duration_ms": 240, "speech_pad_ms": 300},
                )
                part = [
                    [round(first / RATE + segment.start, 3), round(first / RATE + segment.end, 3),
                     " ".join(segment.text.split())]
                    for segment in recognized
                    if segment.text.strip() and not (segment.no_speech_prob > 0.65 and segment.avg_logprob < -1)
                ]
                segments.extend(part)
                write_file(checkpoint, json.dumps(part, ensure_ascii=False))
                print(f"Transcribed section {index}/{len(cuts) - 1}", flush=True)

    if not segments:
        raise ValueError("No Finnish speech was detected")
    segments.sort(key=lambda segment: segment[0])
    write_file(completed, json.dumps(segments, ensure_ascii=False))
    return segments


def passages_from(segments):
    passages = []
    current = []
    for start, end, content, *_ in segments:
        if current:
            length = sum(len(cue[2]) + 1 for cue in current)
            if (start - current[-1][1] >= 2.5 or length + len(content) > 370
                    or end - current[0][0] > 28
                    or (length >= 140 and SENTENCE_END.search(current[-1][2]))):
                passages.append((current[0][0], " ".join(cue[2] for cue in current)))
                current = []
        current.append((start, end, content))
    if current:
        passages.append((current[0][0], " ".join(cue[2] for cue in current)))
    return passages


def translate(passages, model, threads):
    from ctranslate2 import Translator
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    translator = Translator(str(model), device="cpu", compute_type="int8", intra_threads=threads)
    sentences_by_passage = [SENTENCE_SPLIT.split(text) for _, text in passages]
    sentences = [sentence for group in sentences_by_passage for sentence in group]
    encoded = tokenizer.encode_batch(sentences, add_special_tokens=False)
    sources = [["fin_Latn", *sentence.tokens, "</s>"] for sentence in encoded]

    translated = []
    for offset in range(0, len(sources), 48):
        batch = sources[offset:offset + 48]
        results = translator.translate_batch(
            batch, target_prefix=[["eng_Latn"]] * len(batch),
            max_batch_size=16, beam_size=3, max_input_length=512, max_decoding_length=280,
        )
        for result, original in zip(results, sentences[offset:offset + len(batch)], strict=True):
            ids = [tokenizer.token_to_id(token) for token in result.hypotheses[0]]
            english = " ".join(tokenizer.decode(ids, skip_special_tokens=True).split())
            translated.append(english or f"[Untranslated Finnish: {original}]")
        print(f"Translated {len(translated)}/{len(sentences)} sentences", flush=True)

    index = 0
    for (start, finnish), group in zip(passages, sentences_by_passage, strict=True):
        end = index + len(group)
        yield start, finnish, " ".join(translated[index:end])
        index = end


def job_cache(video):
    attrs = video.stat()
    key = json.dumps([str(video), attrs.st_size, attrs.st_mtime_ns, ASR_REVISION, 1])
    fingerprint = hashlib.sha256(key.encode()).hexdigest()[:24]
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    path = root / "finnish-subtitles" / "jobs" / fingerprint
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_pipeline(video, output_dir, threads, overwrite):
    duration = media_duration(video)
    finnish_text = output_dir / f"{video.stem}.fi.txt"
    english_text = output_dir / f"{video.stem}.en.txt"
    timings = output_dir / f"{video.stem}.timings.json"
    subtitles = output_dir / f"{video.stem}.srt"
    cache = job_cache(video)
    with (cache / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for path in (finnish_text, english_text, timings, subtitles):
            if path.exists() and not overwrite:
                raise FileExistsError(f"{path} exists. Choose another --output-dir or pass --overwrite.")
        speech_model, translation_model = model_paths()
        segments = transcribe(video, speech_model, threads, cache)
        passages = passages_from(segments)
        write_file(finnish_text, transcript_text("Suomenkielinen litterointi", passages))
        write_file(timings, json.dumps(segments, ensure_ascii=False) + "\n")

        bilingual = list(translate(passages, translation_model, threads))
        cues = build_cues(segments, bilingual)
        write_file(english_text, transcript_text("English translation of the Finnish transcript",
                                               ((start, en) for start, _, en in bilingual)))
        write_file(subtitles, srt_text(cues, video_duration=duration))
    print(f"Wrote {len(cues)} bilingual cues to {subtitles}", flush=True)
