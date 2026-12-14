"""Align and format bilingual SubRip cues from timed Finnish speech."""

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from html import escape

LINE_WIDTH = 48
IDEAL_CUE_CHARS = 69
MAX_CUE_SECONDS = 8.0
TIMESTAMPED_TEXT = re.compile(r"^\[(\d{2,}:\d{2}:\d{2})\] (.+)$", re.MULTILINE)
SENTENCE_END = re.compile(r"""[.!?]+["'”’)\]]*$""")
ABBREVIATIONS = {"esim.", "jne.", "mm.", "ns.", "n.", "vrt.", "mr.", "mrs.", "dr.", "e.g.", "i.e."}
CONNECTORS = {"ja", "tai", "että", "kun", "jos", "mutta", "kuin", "se", "the", "a", "an",
              "and", "or", "that", "to", "of", "but", "if", "when", "in", "with"}


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    finnish: tuple[str, ...]
    english: tuple[str, ...]


def format_clock(seconds):
    hours, seconds = divmod(int(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def format_srt_time(seconds):
    seconds, milliseconds = divmod(round(seconds * 1000), 1000)
    return f"{format_clock(seconds)},{milliseconds:03}"


def transcript_text(title, passages):
    return title + "\n\n" + "\n\n".join(
        f"[{format_clock(start)}] {content}" for start, content in passages
    ) + "\n"


def line_breaks(tokens):
    text = " ".join(tokens)
    if len(text) <= LINE_WIDTH:
        return (text,)
    candidates = []
    for index in range(1, len(tokens)):
        first = " ".join(tokens[:index])
        second = text[len(first) + 1:]
        if len(first) <= LINE_WIDTH and len(second) <= LINE_WIDTH:
            weak_break = tokens[index - 1].casefold() in CONNECTORS
            candidates.append((abs(len(first) - len(second)) + 8 * weak_break, first, second))
    if candidates:
        _, first, second = min(candidates)
        return first, second
    if len(tokens) == 1:
        return (text,)
    return ()


def boundary_kind(token):
    if SENTENCE_END.search(token) and token.casefold() not in ABBREVIATIONS:
        return 2
    if token.rstrip('"”’)').endswith((",", ":", ";", "—")):
        return 1
    return 0


def partition(tokens, count, preferred, reference_breaks=(), timed_words=()):
    """Find readable blocks with word breaks close to the matching language."""
    token_count = len(tokens)
    position = [0]
    for token in tokens:
        position.append(position[-1] + len(token) + 1)

    @lru_cache(maxsize=None)
    def fit(start, end):
        return line_breaks(tuple(tokens[start:end]))

    @lru_cache(maxsize=None)
    def best(start, block):
        if block == count:
            return (0, ()) if start == token_count else (math.inf, ())
        remaining = count - block - 1
        max_end = token_count - remaining
        ends = range(start + 1, max_end + 1) if remaining else (token_count,)
        winner = (math.inf, ())
        for end in ends:
            size = position[end] - position[start] - 1
            if end - start > 1 and size > 2 * LINE_WIDTH + 1:
                break
            if not fit(start, end):
                continue
            cost = ((size - IDEAL_CUE_CHARS) / 43) ** 2
            if size < 19:
                cost += (19 - size) / 15
            if timed_words:
                span = timed_words[end - 1].end - timed_words[start].start
                if span > MAX_CUE_SECONDS and end - start > 1:
                    break
                cost += max(0.0, 1.15 - span) * 1.2
            if remaining:
                boundary = boundary_kind(tokens[end - 1])
                fraction = position[end] / position[-1]
                cost += ((fraction - preferred[block]) * count) ** 2 * 4.5
                cost -= 0.81 * boundary
                if tokens[end - 1].casefold() in CONNECTORS:
                    cost += 0.65
                if reference_breaks:
                    cost += 0.35 * abs(boundary - reference_breaks[block])
                if timed_words:
                    pause = timed_words[end].start - timed_words[end - 1].end
                    cost -= min(max(pause, 0), 1.1) * 1.2
            tail_cost, tail_ends = best(end, block + 1)
            if cost + tail_cost < winner[0]:
                winner = (cost + tail_cost, (end, *tail_ends))
        return winner

    return best(0, 0)[1]


def chunks(tokens, ends):
    start = 0
    for end in ends:
        yield line_breaks(tuple(tokens[start:end]))
        start = end


def make_passage_cues(words, english):
    finnish_tokens = [word.text for word in words]
    english_tokens = english.split()
    if not english_tokens:
        raise ValueError(f"Missing English at {format_clock(words[0].start)}")

    text_size = max(len(" ".join(finnish_tokens)), len(english))
    min_count = max(1, math.ceil(text_size / (2 * LINE_WIDTH + 2)),
                    math.ceil((words[-1].end - words[0].start) / MAX_CUE_SECONDS))
    preferred_count = max(min_count, round(text_size / IDEAL_CUE_CHARS))
    max_count = min(len(finnish_tokens), len(english_tokens))
    count = min(max_count, preferred_count)

    for count in range(count, max_count + 1):
        finnish_ends = partition(finnish_tokens, count, [(i + 1) / count for i in range(count)],
                                 timed_words=words)
        if not finnish_ends:
            continue
        total = sum(len(token) + 1 for token in finnish_tokens)
        reference = [sum(len(token) + 1 for token in finnish_tokens[:i]) / total for i in finnish_ends]
        reference_breaks = [boundary_kind(finnish_tokens[i - 1]) for i in finnish_ends]
        english_ends = partition(english_tokens, count, reference, reference_breaks=reference_breaks)
        if english_ends:
            break
    else:
        # A rare translation can have substantially fewer words than its source.
        # Keep all text even if a single unusually long passage needs more lines.
        return [Cue(words[0].start, words[-1].end,
                    wrap_all(finnish_tokens), wrap_all(english_tokens))]

    starts = (0, *finnish_ends[:-1])
    return [
        Cue(words[start].start, words[end - 1].end, fi, en)
        for start, end, fi, en in zip(
            starts, finnish_ends, chunks(finnish_tokens, finnish_ends),
            chunks(english_tokens, english_ends), strict=True
        )
    ]


def wrap_all(tokens):
    lines = []
    current = ""
    for token in tokens:
        if current and len(current) + len(token) + 1 > LINE_WIDTH:
            lines.append(current)
            current = token
        else:
            current = f"{current} {token}".lstrip()
    if current:
        lines.append(current)
    return tuple(lines)


def timed_words(segments):
    result = []
    for index, (start, end, text, *_) in enumerate(segments):
        if index + 1 < len(segments):
            end = min(end, segments[index + 1][0])
        end = max(start, end)
        tokens = text.split()
        total = sum(len(token) + 1 for token in tokens)
        used = 0
        for token in tokens:
            first = start + (end - start) * used / total
            used += len(token) + 1
            last = start + (end - start) * used / total
            result.append(Word(token, first, last))
    return result


def build_cues(segments, passages):
    words = timed_words(segments)
    offset = 0
    cues = []
    for start, finnish, english in passages:
        tokens = finnish.split()
        span = words[offset:offset + len(tokens)]
        if tokens != [word.text for word in span] or format_clock(start) != format_clock(span[0].start):
            raise ValueError(f"Finnish transcript and timing data differ at {format_clock(start)}")
        cues.extend(make_passage_cues(span, english))
        offset += len(tokens)
    if offset != len(words):
        raise ValueError("The Finnish transcript omits some of the timing data")
    return cues


def parse_transcripts(finnish, english):
    fi = TIMESTAMPED_TEXT.findall(finnish)
    en = TIMESTAMPED_TEXT.findall(english)
    if not fi or len(fi) != len(en):
        raise ValueError("Expected the same number of timestamped Finnish and English passages")
    for (fi_time, fi_text), (en_time, en_text) in zip(fi, en, strict=True):
        if fi_time != en_time:
            raise ValueError(f"Transcript timestamps differ at {fi_time} and {en_time}")
        hours, minutes, seconds = map(int, fi_time.split(":"))
        yield 3600 * hours + 60 * minutes + seconds, fi_text, en_text


def srt_text(cues, video_duration=None):
    blocks = []
    previous_end_ms = 0
    for index, cue in enumerate(cues):
        start_ms = max(previous_end_ms, round(cue.start * 1000))
        next_ms = round(cues[index + 1].start * 1000) if index + 1 < len(cues) else None
        end_ms = max(round(cue.end * 1000) + 160, start_ms + 900)
        if next_ms is not None:
            # Leave a minimal gap and reserve at least 1 ms for every later cue.
            end_ms = min(end_ms, max(next_ms - 1, start_ms + 1))
        if video_duration is not None:
            end_ms = min(end_ms, round(video_duration * 1000))
        if end_ms <= start_ms:
            raise ValueError(f"Subtitle {index + 1} has no display time")
        finnish = "\n".join(escape(line, quote=False) for line in cue.finnish)
        english = "\n".join(escape(line, quote=False) for line in cue.english)
        blocks.append(
            f"{index + 1}\n{format_srt_time(start_ms / 1000)} --> {format_srt_time(end_ms / 1000)}"
            f"\n{finnish}\n<i>{english}</i>"
        )
        previous_end_ms = end_ms
    return "\n\n".join(blocks) + "\n"
