"""Read SRT and WebVTT cues without depending on index or blank-line offsets."""

import logging
import re
from itertools import groupby
from pathlib import Path

from whisper_prep.generation.typing import Utterance
from whisper_prep.text import VTT_WORD_TIMESTAMP, clean_subtitle_markup, render_subtitle_tags

CLOCK = r"(?:\d+:)?\d{2}:\d{2}"
TIMESTAMP = CLOCK + r"[.,]\d{1,3}"
TIMING_LINE = re.compile(rf"^\s*({TIMESTAMP})\s*-->\s*({TIMESTAMP})(?:\s+.*)?$")
CUE_SETTINGS = r"(?:[ \t]+[\w-]+:\S+)*"
MISSING_DELIMITER = re.compile(rf"\s*-?{TIMESTAMP}[\W_]*-?{TIMESTAMP}{CUE_SETTINGS}\s*")
TIMING_END = re.compile(rf"\s*-?{TIMESTAMP}{CUE_SETTINGS}\s*")
VTT_HEADER = re.compile(r"\A\s*WEBVTT(?:[ \t][^\n]*)?(?:\n[ \t]*[A-Za-z][\w-]*[=:][^\n]*)*(?=\n|$)")
VTT_METADATA = re.compile(r"NOTE(?:[ \t]|$)|(?:STYLE|REGION)[ \t]*$")


def milliseconds(value: str) -> int:
    if not re.fullmatch(TIMESTAMP, value):
        raise ValueError(f"Invalid subtitle timestamp: {value!r}")
    clock, fraction = re.split(r"[.,]", value)
    parts = [int(part) for part in clock.split(":")]
    if len(parts) == 2:
        parts.insert(0, 0)
    hours, minutes, seconds = parts
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Invalid subtitle timestamp: {value!r}")
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + int(fraction.ljust(3, "0"))


def read_subtitle_text(path: str | Path) -> str:
    raw = Path(path).read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        logging.getLogger(__name__).warning("Reading %s as Windows-1252", path)
        return raw.decode("cp1252")


def _display_lines(body: list[str], cue_text: str) -> tuple[list[str], int | None]:
    if len(body) == 1 and "<" not in body[0] and r"\N" not in body[0]:
        return [cue_text], None  # A single line cannot carry text above a new line.
    raw_lines = render_subtitle_tags("\n".join(body)).replace(r"\N", "\n").splitlines()
    if len(raw_lines) < 2:
        return [cue_text], None
    lines = []
    first_word_timing = None
    for line in raw_lines:
        if first_word_timing is None and VTT_WORD_TIMESTAMP.search(line):
            first_word_timing = len(lines)
        visible = clean_subtitle_markup(line)
        if visible:
            lines.append(visible)
    return lines, first_word_timing


def _carried_lines(previous: list[str], current: list[str]) -> int:
    """Count complete trailing lines redisplayed above a new final line."""
    if not previous or len(current) < 2 or current == previous:
        return 0
    for count in range(min(len(previous), len(current) - 1), 0, -1):
        if previous[-1] == current[count - 1] and previous[-count:] == current[:count]:
            return count if any(line != previous[-1] for line in current[count:]) else 0
    return 0


def _rolling_error(path, line: int, is_vtt: bool) -> ValueError:
    kind = "WebVTT" if is_vtt else "SRT"
    return ValueError(
        f"Detected rolling {kind} captions in {path}:{line}. "
        "Convert them to non-rolling subtitles before preparing this file."
    )


def _untimed_error(path, number, text, previous_body):
    message = f"No valid subtitle timing lines in {path}:{number}: {text!r}"
    if previous_body is not None:
        message += (
            ". In subtitles, an empty line ends a cue. Restore the timing for these words"
            " or put them back inside the intended cue."
        )
        if not any(line.strip() for line in previous_body):
            message += (
                " If FFmpeg or yt-dlp converted this file from rolling WebVTT,"
                " convert the source to non-rolling subtitles first."
            )
    return ValueError(message)


def _looks_like_timing(line, previous_line):
    left, arrow, right = line.partition("-->")
    if not arrow:
        # A punctuation-only or missing delimiter between two full timestamps.
        return MISSING_DELIMITER.fullmatch(line) is not None
    left = left.strip()
    if re.fullmatch(rf"-?{CLOCK}[.,](?:\S*|[\d \t]*)", left):
        return True
    if not TIMING_END.fullmatch(right):
        return False
    # A clock-like start may have a damaged field. A preceding numeric ID
    # also identifies an otherwise unrecognizable single-token start.
    return (
        not left
        or re.fullmatch(r"-?\d+:\S*(?:[ \t]+\d\S*)*", left) is not None
        or (previous_line.strip().isdigit() and len(left.split()) == 1)
    )


def _timed_cues(text, path, is_vtt):
    if is_vtt:
        # A file header may include metadata such as X-TIMESTAMP-MAP.
        text = VTT_HEADER.sub(lambda match: "\n" * match[0].count("\n"), text, count=1)

    def empty_line(line):
        return line == "" if is_vtt else not line.strip()

    cues = []
    next_line = 1
    for separator, lines in groupby(text.splitlines(), key=empty_line):
        block = list(lines)
        first_line = next_line
        next_line += len(block)
        if separator:
            continue
        if is_vtt and VTT_METADATA.match(block[0].lstrip()):
            # A timing on the second line makes the first line a cue identifier.
            if len(block) == 1 or not TIMING_LINE.fullmatch(block[1]):
                continue

        timings = []
        broken_timings = []
        for offset, line in enumerate(block):
            match = TIMING_LINE.fullmatch(line)
            if match:
                timings.append((offset, match))
            elif (not timings and "-->" in line) or _looks_like_timing(
                line, block[offset - 1] if offset else ""
            ):
                broken_timings.append(offset)

        # An identified cue has exactly one ID immediately before its timing.
        # In WebVTT the ID may contain a literal single-hyphen arrow.
        prefix = timings[0][0] if timings else len(block)
        identifier = None
        if timings and prefix:
            candidate = block[prefix - 1]
            if candidate.strip().isdigit() or (is_vtt and "-->" not in candidate):
                identifier = prefix - 1
                prefix -= 1
        for offset in broken_timings:
            if offset != identifier:
                raise ValueError(
                    f"Invalid subtitle timing line in {path}:{first_line + offset}: {block[offset]!r}"
                )
        for offset in range(prefix):
            if block[offset].strip():
                previous_body = cues[-1][2] if cues else None
                raise _untimed_error(
                    path, first_line + offset, "\n".join(block[offset:prefix]), previous_body
                )

        for position, (start, match) in enumerate(timings):
            has_next = position + 1 < len(timings)
            stop = timings[position + 1][0] if has_next else len(block)
            body = block[start + 1 : stop]
            # Missing separators are supported for numeric cue IDs.
            if has_next and len(body) > 1:
                if body[-1].strip().isdigit():
                    body.pop()
                elif (
                    is_vtt
                    and not body[-2].strip()
                    and body[-1].strip()
                    and any(line.strip() for line in body[:-2])
                ):
                    raise ValueError(
                        f"Ambiguous WebVTT cue identifier in {path}:{first_line + stop - 1}."
                        " Separate cues with an empty line."
                    )
            cues.append((first_line + start, match, body))
    return cues


def read_cues(path: str | Path) -> list[Utterance]:
    text = read_subtitle_text(path).replace("\r\n", "\n").replace("\r", "\n")
    is_vtt = Path(path).suffix.lower() == ".vtt"
    timed = _timed_cues(text, path, is_vtt)
    cues = []
    previous_lines = []
    carry_positions = []
    for position, (number, match, body) in enumerate(timed):
        try:
            start = milliseconds(match[1])
            end = milliseconds(match[2])
        except ValueError as exc:
            raise ValueError(
                f"Invalid subtitle timing line in {path}:{number}: {match[0]!r}. {exc}"
            ) from exc
        cue_text = clean_subtitle_markup(" ".join(body))
        if not cue_text or cue_text == ".":
            previous_lines = []
            continue
        cue = Utterance(cue_text, start, end)
        display, first_timing = _display_lines(body, cue_text)
        if previous_lines and len(display) > 1:
            previous = cues[-1]
            gap = abs(cue.start - previous.end)
            # Allow a few video frames at a display change. A word timing on the
            # supposedly carried text gives that line its own speech alignment.
            carried = _carried_lines(previous_lines, display) if gap <= 100 else 0
            if carried and (first_timing is None or first_timing >= carried):
                if carry_positions and carry_positions[-1] == position - 1:
                    raise _rolling_error(path, timed[carry_positions[-1]][0], is_vtt)
                transition = 0 < previous.end - previous.start < 20
                word_timed = first_timing is not None and first_timing < len(display)
                if gap <= 20 and (transition or word_timed):
                    raise _rolling_error(path, number, is_vtt)
                carry_positions.append(position)
        previous_lines = display
        cues.append(cue)
    # Dialogue may accumulate in separate pairs rather than in one continuous run.
    if carry_positions and 2 * len(carry_positions) > len(cues) - 1:
        raise _rolling_error(path, timed[carry_positions[0]][0], is_vtt)
    if carry_positions:
        logging.getLogger(__name__).warning(
            "%s:%d repeats complete lines of the previous cue (%d such cue(s) in the file). "
            "Keep a repeated line only if it was spoken again.",
            path,
            timed[carry_positions[0]][0],
            len(carry_positions),
        )
    return cues
