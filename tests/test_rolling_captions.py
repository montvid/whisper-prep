import json
import logging

import pytest

from tests.test_followup_review_regressions import folder_config
from tests.test_review_regressions import stamp, wav
from whisper_prep import main
from whisper_prep.subtitling.parse import read_cues


def write_track(path, cues):
    vtt = path.suffix == ".vtt"
    blocks = []
    for index, (start, end, body) in enumerate(cues, 1):
        timing = f"{stamp(start)} --> {stamp(end)}"
        blocks.append(f"{index}\n{timing.replace(',', '.') if vtt else timing}\n{body}")
    path.write_text(("WEBVTT\n\n" if vtt else "") + "\n\n".join(blocks) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("suffix", ["srt", "vtt"])
@pytest.mark.parametrize(
    "first,following",
    [
        ("HELLO AND WELCOME", "HELLO AND WELCOME\nTO THE EVENING NEWS"),
        ("- Kur eini?", "<i>- Kur eini?</i>\n- Namo."),
    ],
)
def test_markerless_rolling_captions_fail_before_audio_is_written(
    tmp_path, suffix, first, following
):
    source = tmp_path / "source"
    wav(source / "news.wav", 3)
    path = write_track(source / f"news.{suffix}", [(0, 1000, first), (1040, 2600, following)])
    with pytest.raises(RuntimeError, match="during preflight"):
        main(folder_config(tmp_path, source))
    (error,) = json.loads(
        (tmp_path / "output/case/train/created_dataset/data.errors.json").read_text()
    )
    assert "rolling" in error["message"] and "non-rolling" in error["message"]
    assert f"{path}:{8 if suffix == 'vtt' else 6}" in error["message"]
    assert not list((tmp_path / "output").rglob("*.flac"))


@pytest.mark.parametrize("line_break", ["\n", "<br/>", "</p><p>", r"\N"])
def test_sliding_and_accumulating_displays_are_detected_inside_an_ordinary_track(
    tmp_path, line_break
):
    displays = [
        ["Intro"],
        ["Title"],
        ["Presenter"],
        ["One", "Two", "Three"],
        ["Two", "Three", "Four"],
        ["Two", "Three", "Four", "Five"],
        ["Outro"],
    ]
    path = write_track(
        tmp_path / "news.srt",
        [(i * 1000, (i + 1) * 1000, line_break.join(lines)) for i, lines in enumerate(displays)],
    )
    with pytest.raises(ValueError, match="rolling SRT"):
        read_cues(path)


def test_disjoint_accumulating_dialogue_pairs_can_dominate_a_track(tmp_path):
    bodies = [
        "- Where?",
        "- Where?\n- Home.",
        "- Today?",
        "- Today?\n- Yes.",
        "- Alone?",
        "- Alone?\n- No.",
    ]
    path = write_track(
        tmp_path / "dialogue.vtt",
        [(i * 1000, (i + 1) * 1000, body) for i, body in enumerate(bodies)],
    )
    with pytest.raises(ValueError, match="rolling WebVTT"):
        read_cues(path)


def test_cleaned_youtube_srt_keeps_its_short_transition_as_evidence(tmp_path):
    path = write_track(
        tmp_path / "converted.srt",
        [
            (0, 1000, "First phrase"),
            (1000, 1010, "First phrase"),
            (1010, 2000, "First phrase\nNew phrase"),
            (2000, 3000, "Only once"),
        ],
    )
    with pytest.raises(ValueError, match="rolling SRT"):
        read_cues(path)


@pytest.mark.parametrize("suffix", ["srt", "vtt"])
def test_real_repetitions_and_unrelated_multiline_cues_survive(tmp_path, suffix):
    cues = [
        (0, 1000, "Again"),
        (1000, 2000, "Again"),
        (2000, 3000, "Again\nPlease"),  # One isolated echo in a longer track.
        (3000, 4000, "Again\nPlease"),  # The complete display is repeated.
        (4500, 5500, "Please\nStay here"),  # A pause before the repeated phrase.
        (5500, 6500, "Stay here with me\nTomorrow"),  # Only part of a line matches.
    ]
    path = write_track(tmp_path / f"ordinary.{suffix}", cues)
    assert [cue.text for cue in read_cues(path)] == [body.replace("\n", " ") for _, _, body in cues]


def test_fresh_word_timings_on_a_carried_line_are_evidence_of_new_speech(tmp_path):
    path = write_track(
        tmp_path / "lyrics.vtt",
        [
            (0, 1000, "Sing\nWith me"),
            (1000, 2000, "Sing\nWith<00:01.500> me\nAgain"),
        ],
    )
    assert [cue.text for cue in read_cues(path)] == ["Sing With me", "Sing With me Again"]


@pytest.mark.parametrize(
    "start,second,expected",
    [
        (1101, "Oh yes\nHere we go", "Oh yes Here we go"),
        (1000, "Oh yes\nOh yes", "Oh yes Oh yes"),
        (1000, '<span title="<br/>">Oh yes</span> here we go', "Oh yes here we go"),
    ],
)
def test_two_cues_need_a_visible_continuous_roll(tmp_path, start, second, expected):
    path = write_track(tmp_path / "song.srt", [(0, 1000, "Oh yes"), (start, 2000, second)])
    assert [cue.text for cue in read_cues(path)] == ["Oh yes", expected]


def test_an_isolated_carry_is_kept_but_reported(tmp_path, caplog):
    ordinary = [f"Ordinary line {i}" for i in range(8)]
    bodies = ordinary[:4] + ["- Kur eini?", "- Kur eini?\n- Namo."] + ordinary[4:]
    path = write_track(
        tmp_path / "film.srt", [(i * 1000, (i + 1) * 1000, body) for i, body in enumerate(bodies)]
    )
    with caplog.at_level(logging.WARNING, logger="whisper_prep.subtitling.parse"):
        assert len(read_cues(path)) == 10
    (record,) = caplog.records
    assert record.getMessage().startswith(f"{path}:22 repeats complete lines of the previous cue")


def test_one_carry_in_three_cues_is_not_a_majority(tmp_path):
    bodies = ["Intro", "- Kur eini?", "- Kur eini?\n- Namo."]
    path = write_track(
        tmp_path / "short.srt", [(i * 1000, (i + 1) * 1000, body) for i, body in enumerate(bodies)]
    )
    assert len(read_cues(path)) == 3


def test_a_rolling_run_is_reported_at_its_first_carry(tmp_path):
    displays = ["Intro", "Title", "Presenter", "One\nTwo\nThree", "Two\nThree\nFour"]
    displays += ["Two\nThree\nFour\nFive", "Outro"]
    path = write_track(
        tmp_path / "news.srt", [(i * 1000, (i + 1) * 1000, body) for i, body in enumerate(displays)]
    )
    with pytest.raises(ValueError) as error:
        read_cues(path)
    assert f"{path}:20." in str(error.value)


def test_an_identical_display_is_not_a_carry_even_if_it_starts_and_ends_alike(tmp_path):
    display = "Taip\nNe\nTaip"
    path = write_track(tmp_path / "chant.srt", [(0, 1000, display), (1000, 2000, display)])
    assert len(read_cues(path)) == 2


def test_text_after_an_empty_line_inside_a_cue_explains_the_problem(tmp_path):
    # FFmpeg writes the blank first display line of a YouTube cue as an empty line.
    path = tmp_path / "converted.srt"
    path.write_bytes(
        b"1\n00:00:00,000 --> 00:00:02,330\n\r\nhello everyone and welcome\n\n"
        b"2\n00:00:02,330 --> 00:00:02,340\nhello everyone and welcome\r\n \n\n"
    )
    with pytest.raises(ValueError, match="No valid subtitle timing lines") as error:
        read_cues(path)
    assert "an empty line ends a cue" in str(error.value)
    assert "non-rolling subtitles" in str(error.value)


def test_stray_text_before_the_first_cue_keeps_the_plain_message(tmp_path):
    path = tmp_path / "stray.srt"
    path.write_text("stray words\n\n1\n00:00:00,000 --> 00:00:01,000\nHello\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No valid subtitle timing lines") as error:
        read_cues(path)
    assert "empty line" not in str(error.value)


@pytest.mark.parametrize("suffix,identifier,line", [("srt", "2", 5), ("vtt", "next speaker", 7)])
def test_detached_words_before_the_next_cue_identifier_fail_preflight(
    tmp_path, suffix, identifier, line
):
    source = tmp_path / "source"
    wav(source / "film.wav", 2)
    path = write_track(
        source / f"film.{suffix}", [(0, 1000, "Start here"), (1000, 2000, "Finish here")]
    )
    contents = path.read_text().replace("\n\n2\n", f"\n\nLost spoken sentence\n{identifier}\n")
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(RuntimeError, match="during preflight"):
        main(folder_config(tmp_path, source))
    (error,) = json.loads(
        (tmp_path / "output/case/train/created_dataset/data.errors.json").read_text()
    )
    assert f"{path}:{line}" in error["message"]
    assert "Lost spoken sentence" in error["message"] and "empty line" in error["message"]
    assert not list((tmp_path / "output").rglob("*.flac"))


@pytest.mark.parametrize("suffix,header_lines", [("srt", 0), ("vtt", 2)])
@pytest.mark.parametrize("separator,timing_line", [("\n\n", 6), ("\n", 5)])
@pytest.mark.parametrize("delimiter", ["->", "--", ""])
def test_missing_or_mistyped_timing_delimiter_reports_the_source_line(
    tmp_path, suffix, header_lines, separator, timing_line, delimiter
):
    path = write_track(
        tmp_path / f"film.{suffix}", [(0, 1000, "Hello"), (1000, 2000, "Good morning")]
    )
    contents = path.read_text().replace("\n\n2\n", f"{separator}2\n")
    before, after = contents.rsplit("-->", 1)
    path.write_text(before + delimiter + after, encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid subtitle timing line") as error:
        read_cues(path)
    assert f"{path}:{header_lines + timing_line}:" in str(error.value)
    assert "rolling" not in str(error.value)


@pytest.mark.parametrize(
    "timing,body",
    [("00:00:62,123 --> 00:01:04,000", ""), ("00:00:01,000 --> 00:61:04,000", "Good morning")],
)
def test_out_of_range_subtitle_clocks_are_reported_with_their_line(tmp_path, timing, body):
    path = tmp_path / "range.srt"
    path.write_text(
        f"1\n00:00:00,000 --> 00:00:01,000\nHello\n\n2\n{timing}\n{body}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid subtitle timing line") as error:
        read_cues(path)
    assert f"{path}:6:" in str(error.value)
    assert timing in str(error.value)


@pytest.mark.parametrize("timing", ["00:01, 250 --> 00:02.500", "BROKEN --> 00:02.500"])
@pytest.mark.parametrize("separator,line", [("\n\n", 6), ("\n", 5)])
def test_malformed_start_with_a_valid_arrow_reports_its_timing_line(
    tmp_path, timing, separator, line
):
    path = tmp_path / "clock.srt"
    path.write_text(
        f"1\n00:00.000 --> 00:01.000\nOpening{separator}2\n{timing}\nMore speech\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid subtitle timing line") as error:
        read_cues(path)
    assert f"{path}:{line}:" in str(error.value)
    assert timing in str(error.value)


@pytest.mark.parametrize(
    "filename,carry_end,final_body,first_carry_line",
    [
        ("bridge.srt", 2010, "Beta\nGamma", 10),
        ("words.vtt", 3000, "Beta\nGamma<00:03.250> word", 12),
    ],
)
def test_rolling_run_reports_its_first_carry_when_rules_overlap(
    tmp_path, filename, carry_end, final_body, first_carry_line
):
    path = write_track(
        tmp_path / filename,
        [
            (0, 1000, "Intro"),
            (1000, 2000, "Alpha"),
            (2000, carry_end, "Alpha\nBeta"),
            (carry_end, 4000, final_body),
        ],
    )
    with pytest.raises(ValueError, match="rolling") as error:
        read_cues(path)
    assert f"{path}:{first_carry_line}." in str(error.value)


def test_webvtt_identifiers_header_metadata_and_spoken_arrows_are_preserved(tmp_path):
    path = tmp_path / "named.vtt"
    path.write_text(
        "WEBVTT - Film\nKind: captions\nLanguage: en\n\nNOTE reviewed\nignore --> this\n\n"
        "00:00.500 -> 00:01.500\n00:00.000 --> 00:01.000\nA -> B on the sign\n\n"
        "Second speaker\n00:01.000 --> 00:02.000\n00:01.250 is where the sign says A --> B.\n\n"
        "00:02.000 --> 00:03.000\n00:01.000 -- 00:02.500 was the recorded interval.\n",
        encoding="utf-8",
    )
    assert [cue.text for cue in read_cues(path)] == [
        "A -> B on the sign",
        "00:01.250 is where the sign says A --> B.",
        "00:01.000 -- 00:02.500 was the recorded interval.",
    ]


@pytest.mark.parametrize(
    "identifier", ["NOTE chapter two", "STYLE", "REGION", "STYLE interview", "REGION north"]
)
def test_webvtt_metadata_names_can_identify_a_timed_cue(tmp_path, identifier):
    path = tmp_path / "named.vtt"
    path.write_text(
        f"WEBVTT\n\n{identifier}\n00:00.000 --> 00:01.000\nOpening words\n",
        encoding="utf-8",
    )
    assert [cue.text for cue in read_cues(path)] == ["Opening words"]
