# Later review rounds

These changes follow the [follow-up review corrections](review-followup.md).

## Second follow-up review (`8e39593`)

| Finding | Change | Regression coverage |
| --- | --- | --- |
| Rolling WebVTT | Preflight rejects a WebVTT file when a cue repeats the previous cue's last line above new words and a short transition cue or new word timings confirm the roll. A cue identifier after a whitespace-only line is rejected instead of becoming text. | `test_rolling_webvtt_is_rejected_in_preflight`, `test_ordinary_repetition_and_word_timed_webvtt_keep_their_spoken_text`, `test_whitespace_only_webvtt_separator_cannot_leak_a_cue_identifier` |
| Fragment removal | `drop_text` keeps the original spacing before `?`, `!`, `:` and `;`. | `test_glued_fragment_preserves_the_original_punctuation_boundary` |
| Subtitle HTML | `<br>`, `<p>` and `<div>` separate words. Presentation tags are removed even when a quoted attribute contains `>`. Other angle-bracket text is kept. | `test_converted_subtitle_html_preserves_word_boundaries_and_literal_text` |
| Recording names | Names that differ only in non-ASCII letters, combining marks or repeated underscores stay distinct. | `test_distinct_recording_names_preserve_unicode_and_literal_underscores` |
| Reversed filtered cue | A reversed cue that contains a filter word still blocks its audio interval. | `test_reversed_filtered_cue_audio_is_excluded_from_the_saved_flacs` |
| Untested checks | Cues shorter than one 20 ms timestamp step are reported. Missing mapped audio fails preflight before any file is encoded. The LIEPA-3 export rejects FLAC that is not mono 16 kHz PCM16. | `test_subtick_cues_are_reported_and_a_full_tick_survives`, `test_missing_mapped_audio_fails_preflight_before_encoding_other_files`, `test_export_rejects_valid_flac_with_the_wrong_audio_format` |

## Changes reviewed in the fourth round

| Commit | Change | Regression coverage |
| --- | --- | --- |
| `23d6e52` | Rolling-caption detection covers SRT as well as WebVTT, including displays that carry several complete lines. A file is rejected for two consecutive carry-forwards, or when carry-forwards make up a strict majority of cue changes. A single roll within 20 ms of the previous cue is rejected when that cue is a short transition cue or the roll adds word-timed text. | `tests/test_rolling_captions.py` |
| `6aca318` | `audio_format` defaults to lossless 16-bit FLAC instead of MP3. | `test_generate_data`; the Hub tests compare FLAC and MP3 windows |
| `b97b957` | `pyarrow>=21,<26`, because PyArrow 26 refuses to import with NumPy 1.x. | CI installation |

## Fourth review (`5d4af94`, `9018df5`, `77399f1`)

| Finding | Change | Regression coverage |
| --- | --- | --- |
| S1 | A file whose carried lines stay below the rolling limits is accepted with a warning that names the first such cue. The repeated words may not have been spoken again. | `test_an_isolated_carry_is_kept_but_reported` |
| S2 | Added coverage for one carry in three cues, the first reported line in a run of plain rolling captions, and identical displays. | `test_one_carry_in_three_cues_is_not_a_majority`, `test_a_rolling_run_is_reported_at_its_first_carry`, `test_an_identical_display_is_not_a_carry_even_if_it_starts_and_ends_alike` |
| S3 | Added a diagnostic for a detached block of plain text after a timed cue. This occurs in some YouTube captions converted to SRT by FFmpeg or yt-dlp. | `test_text_after_an_empty_line_inside_a_cue_explains_the_problem`, `test_stray_text_before_the_first_cue_keeps_the_plain_message` |
| S4 | `data.summary.json` accounts for every cut record: `output_records` equals `subsampled_silence_records` + `filtered_records` + `exported_records`. | `test_summary_accounts_for_every_record_removed_after_cutting` |

## Validation through `7a6ef4e` on 2 December 2026

- **Tests:** 263 passed on Python 3.12 (CPU), with the 11 Hub tests deselected. GitHub Actions
  passed on Python 3.11 and 3.12.
- **Static checks:** Ruff and the lockfile check passed.
- **LIEPA-3 output:** with the runner's settings, sample clips give identical labels, prompts,
  FLAC windows and generated subtitles at `8df79ed` (which built the published data),
  `8e39593`, `b97b957` and `77399f1`. Only `data.summary.json` gains the three new counts.

## Follow-up to the fourth review

- The pipeline publishes `exported_records` after the local Hugging Face save
  succeeds. It replaces the final summary atomically so a write failure
  preserves the cutting diagnostics.
- Silence subsampling records the number of rows removed when the replacement
  manifest is in place. Cleanup then removes the corresponding unused audio.
- Subtitle preflight reports the source line for a broken timing arrow, including
  when the separator before the cue is missing. It also detects detached text
  before a numbered cue, which previously could disappear from the transcript.
- When two consecutive displays carry text forward and the second also matches
  a single-update rolling rule, the diagnostic points to the first carry.

The regression tests exercise failed writes, audio cleanup, and subtitle
preflight through the preparation pipeline.
[Accounting tests](../tests/test_followup_review_regressions.py) ·
[Subtitle tests](../tests/test_rolling_captions.py)
