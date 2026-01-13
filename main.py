#!/usr/bin/env python3
"""
Interview Transcription Pipeline with Speaker Diarization

This script processes audio files using WhisperX for transcription and
pyannote for speaker diarization, producing transcripts with speaker labels.
"""

import argparse
import gc
import os
import re
import sys
import warnings
from difflib import SequenceMatcher

import torch
from dotenv import load_dotenv

import whisperx
from whisperx.diarize import DiarizationPipeline

# =============================================================================
# CONFIGURATION
# =============================================================================

# Device and Model Configuration
DEVICE = "cuda"
COMPUTE_TYPE = "float16"  # Change to "int8" if getting OOM errors
MODEL_DIR = "path/"
INITIAL_BATCH_SIZE = 16

# Transcription Language
LANGUAGE = "nl"  # Language code (e.g., "en", "nl", "de", "fr")

# Export Method Selection
# Options: "robust" (recommended), "sentence", "segment", "word"
EXPORT_METHOD = "robust"

# Quality Mode: Balance between transcript quality and speaker accuracy
# Options: "balanced" (recommended), "max_quality", "max_accuracy"
QUALITY_MODE = "balanced"

# VAD Configuration
USE_SILERO_VAD = True  # Set to False to use pyannote VAD instead

# Pyannote VAD Parameters (only used when USE_SILERO_VAD = False)
PYANNOTE_VAD_ONSET = 0.5  # Speech detection threshold (0.0-1.0)
PYANNOTE_VAD_OFFSET = 0.25  # End of speech threshold (0.0-1.0)

# Diarization Configuration
# Option 1: Set exact speaker count (recommended if known)
NUM_SPEAKERS = None  # Set to exact number (e.g., 2) or None to use min/max
# Option 2: Use min/max range (if speaker count varies or unknown)
MIN_SPEAKERS = 2  # Minimum number of speakers
MAX_SPEAKERS = 3  # Maximum number of speakers

# Segment Filtering
MIN_SEGMENT_DURATION = 0.3  # Minimum diarization segment duration (seconds)

# Speaker Assignment Strategy
USE_CONSERVATIVE_ASSIGNMENT = True  # Set to True for interviews/rapid exchanges

# Authentication using dotEnv
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")


# Audio Processing Directory
AUDIO_DIR = "audio"

# Test Configuration
TEST_FILE = "test/multiple-speakers-16k.wav"
GOLD_STANDARD_FILE = "test/1.mp4_transcription_gold.txt"

# Apply quality mode settings
QUALITY_SETTINGS = {
    "max_quality": {"vad_chunk_size": 20, "min_diarization_segment": 1.5},
    "max_accuracy": {"vad_chunk_size": 5, "min_diarization_segment": 0.7},
    # "balanced": {"vad_chunk_size": 20, "min_diarization_segment": 1.0},
    "balanced": {"vad_chunk_size": 20, "min_diarization_segment": 1.2},
}

VAD_CHUNK_SIZE = QUALITY_SETTINGS[QUALITY_MODE]["vad_chunk_size"]
MIN_DIARIZATION_SEGMENT = QUALITY_SETTINGS[QUALITY_MODE]["min_diarization_segment"]


# =============================================================================
# ENVIRONMENT SETUP
# =============================================================================

# Set up LD_LIBRARY_PATH before any CUDA libraries are loaded
cudnn_path = ".venv/lib/python3.12/site-packages/nvidia/cudnn/lib"
if "LD_LIBRARY_PATH" not in os.environ or cudnn_path not in os.environ.get(
    "LD_LIBRARY_PATH", ""
):
    current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    new_ld_path = f"{cudnn_path}:{current_ld_path}" if current_ld_path else cudnn_path
    os.environ["LD_LIBRARY_PATH"] = new_ld_path
    os.execv(sys.executable, [sys.executable] + sys.argv)

# Enable TF32 for better accuracy on Ampere+ GPUs
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Suppress non-critical warnings
warnings.filterwarnings("ignore", category=UserWarning, module="speechbrain")
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", message=".*torchaudio._backend.list_audio_backends.*")
warnings.filterwarnings("ignore", message=".*Lightning automatically upgraded.*")


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================


def format_timestamp(seconds):
    """Convert seconds to HH:MM:SS.mmm format."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"[{hours:02d}:{minutes:02d}:{secs:06.3f}]"


def cleanup_gpu_memory():
    """Aggressively clean up GPU memory."""
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def log_info(message):
    """Print info message."""
    print(f"✓ {message}")


def log_debug(message):
    """Print debug message."""
    print(f"[DEBUG] {message}")


def log_warning(message):
    """Print warning message."""
    print(f"⚠ {message}")


def log_error(message):
    """Print error message."""
    print(f"✗ {message}")


def log_section(title):
    """Print section header."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# =============================================================================
# TRANSCRIPTION FUNCTIONS
# =============================================================================


def transcribe_with_auto_batch_size(
    model, audio, initial_batch_size=16, min_batch_size=1, chunk_size=30
):
    """
    Transcribe audio with automatic batch size reduction on OOM errors.

    Args:
        model: WhisperX model
        audio: Audio data
        initial_batch_size: Starting batch size (default: 16)
        min_batch_size: Minimum batch size to try (default: 1)
        chunk_size: VAD chunk size for merging segments (default: 30)

    Returns:
        Transcription result
    """
    batch_size = initial_batch_size

    while batch_size >= min_batch_size:
        try:
            print(f"Attempting transcription with batch_size={batch_size}...")
            result = model.transcribe(
                audio, batch_size=batch_size, chunk_size=chunk_size
            )
            log_info(f"Transcription successful with batch_size={batch_size}")
            return result
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                log_error(f"OOM error with batch_size={batch_size}")
                torch.cuda.empty_cache()
                gc.collect()

                batch_size -= 1
                if batch_size >= min_batch_size:
                    print(f"→ Retrying with batch_size={batch_size}...")
                else:
                    log_error(f"Failed: batch_size reached minimum ({min_batch_size})")
                    raise RuntimeError(
                        f"Unable to transcribe even with batch_size={min_batch_size}. "
                        "Try reducing compute_type to 'int8' or use a smaller model."
                    ) from e
            else:
                raise


def normalize_speaker_labels(diarize_segments):
    """
    Normalize speaker labels so SPEAKER_00 is always the first speaker chronologically.

    Args:
        diarize_segments: DataFrame with diarization results

    Returns:
        DataFrame with normalized speaker labels
    """
    diarize_segments = diarize_segments.copy()
    first_speaker = diarize_segments.iloc[0]["speaker"]

    log_debug(f"First speaker chronologically: {first_speaker}")

    if first_speaker == "SPEAKER_01":
        log_debug("Normalizing: Swapping SPEAKER_00 ↔ SPEAKER_01")
        speaker_map = {"SPEAKER_00": "SPEAKER_01", "SPEAKER_01": "SPEAKER_00"}
        diarize_segments["speaker"] = diarize_segments["speaker"].replace(speaker_map)
    else:
        log_debug("Speaker labels already normalized (SPEAKER_00 speaks first)")

    return diarize_segments


# =============================================================================
# EXPORT FUNCTIONS
# =============================================================================


def export_to_text_robust(
    segments,
    diarize_segments,
    output_file="transcription_output.txt",
    include_timestamps=False,
    min_segment_duration=0.5,
):
    """
    Export transcription using robust method that handles word alignment errors.

    This method addresses word alignment problems by:
    1. Using sentence-level timing (not word-level) as primary source
    2. Assigning speakers based on overlap with diarization segments
    3. Filtering out suspicious word alignments
    4. Smart merging to reduce fragmentation

    Args:
        segments: List of transcription segments from Whisper
        diarize_segments: DataFrame with diarization timing
        output_file: Path to output file
        include_timestamps: If True, include timestamps
        min_segment_duration: Minimum diarization segment duration to consider
    """
    log_debug("Starting robust export...")
    log_debug(f"Input: {len(segments)} Whisper segments")
    log_debug(f"Input: {len(diarize_segments)} diarization segments")

    # Filter out very short diarization segments
    diarize_segments = diarize_segments.copy()
    diarize_segments["duration"] = diarize_segments["end"] - diarize_segments["start"]
    original_count = len(diarize_segments)
    diarize_segments = diarize_segments[
        diarize_segments["duration"] >= min_segment_duration
    ].copy()
    filtered_count = len(diarize_segments)
    log_debug(
        f"Filtered out {original_count - filtered_count} diarization segments "
        f"< {min_segment_duration}s"
    )

    output_lines = []

    for seg in segments:
        seg_start = seg.get("start", None)
        seg_end = seg.get("end", None)
        seg_text = seg.get("text", "").strip()

        if seg_start is None or seg_end is None or not seg_text:
            continue

        seg_duration = seg_end - seg_start

        if seg_duration > 10:
            log_warning(
                f"Suspicious segment duration: {seg_duration:.2f}s at {seg_start:.2f}s"
            )

        # Find diarization segment with maximum overlap
        best_speaker = None
        best_overlap = 0

        for _, dia_row in diarize_segments.iterrows():
            dia_start = dia_row["start"]
            dia_end = dia_row["end"]
            speaker = dia_row["speaker"]

            overlap_start = max(dia_start, seg_start)
            overlap_end = min(dia_end, seg_end)
            overlap = max(0, overlap_end - overlap_start)

            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker

        overlap_ratio = best_overlap / seg_duration if seg_duration > 0 else 0

        if best_speaker and overlap_ratio > 0.1:
            output_lines.append(
                {
                    "start": seg_start,
                    "end": seg_end,
                    "speaker": best_speaker,
                    "text": seg_text,
                    "overlap_ratio": overlap_ratio,
                }
            )
        else:
            if output_lines:
                best_speaker = output_lines[-1]["speaker"]
                output_lines.append(
                    {
                        "start": seg_start,
                        "end": seg_end,
                        "speaker": best_speaker,
                        "text": seg_text,
                        "overlap_ratio": 0,
                    }
                )
                print(f"  Using previous speaker for segment at {seg_start:.2f}s")
            else:
                output_lines.append(
                    {
                        "start": seg_start,
                        "end": seg_end,
                        "speaker": "UNKNOWN",
                        "text": seg_text,
                        "overlap_ratio": 0,
                    }
                )
                log_warning(f"No speaker match for first segment at {seg_start:.2f}s")

    log_debug(f"Created {len(output_lines)} segments (before merging)")

    # Smart merging to reduce fragmentation
    merged_lines = []

    for line in output_lines:
        if not merged_lines:
            merged_lines.append(line)
            continue

        prev = merged_lines[-1]
        gap = line["start"] - prev["end"]
        prev_text = prev["text"].strip()
        has_sentence_end = bool(re.search(r"[.!?]$", prev_text))

        same_speaker = prev["speaker"] == line["speaker"]
        short_turn = len(line["text"].split()) < 4
        small_gap = gap < 1.0
        no_sentence_boundary = not has_sentence_end
        short_prev = len(prev["text"].split()) < 4

        should_merge = same_speaker and (
            (short_turn and small_gap)
            or (no_sentence_boundary and small_gap)
            or (short_prev and short_turn and gap < 2.0)
        )

        if should_merge:
            merged_lines[-1]["text"] = prev["text"] + " " + line["text"]
            merged_lines[-1]["end"] = line["end"]
        else:
            merged_lines.append(line)

    log_debug(f"After smart merging: {len(merged_lines)} segments")

    # Final merging of consecutive same-speaker turns
    final_output = []
    for line in merged_lines:
        if final_output and final_output[-1]["speaker"] == line["speaker"]:
            final_output[-1]["text"] = final_output[-1]["text"] + ", " + line["text"]
        else:
            final_output.append(line.copy())

    log_debug(f"After final consecutive merging: {len(final_output)} output turns")

    # Write to file
    with open(output_file, "w", encoding="utf-8") as f:
        for line in final_output:
            timestamp_prefix = (
                f"{format_timestamp(line['start'])} " if include_timestamps else ""
            )
            f.write(f'{timestamp_prefix}{line["speaker"]}: "{line["text"]}"\n')

    log_info(f"Transcription exported (robust method) to: {output_file}")
    print(f"  Total speaker turns: {len(final_output)}")

    if final_output:
        speakers = {}
        for line in final_output:
            spk = line["speaker"]
            speakers[spk] = speakers.get(spk, 0) + 1

        print(f"  Speakers in output: {sorted(speakers.keys())}")
        for speaker in sorted(speakers.keys()):
            print(f"    {speaker}: {speakers[speaker]} turns")

    low_overlap = sum(1 for line in merged_lines if line.get("overlap_ratio", 1) < 0.3)
    if low_overlap > 0:
        print(f"  {low_overlap} segments had low overlap (<30%) - used inference")


def export_to_text_sentence_based(
    segments,
    diarize_segments,
    output_file="transcription_output.txt",
    include_timestamps=False,
    min_segment_duration=1.0,
):
    """
    Export transcription using hybrid sentence-splitting approach.

    This method splits Whisper segments at speaker boundaries using diarization.

    Args:
        segments: List of transcription segments from Whisper
        diarize_segments: DataFrame with raw diarization timing
        output_file: Path to output file
        include_timestamps: If True, include timestamps
        min_segment_duration: Minimum diarization segment duration to consider
    """
    log_debug("Starting hybrid sentence-splitting export...")
    log_debug(f"Input: {len(segments)} Whisper transcription segments")
    log_debug(f"Input: {len(diarize_segments)} diarization segments")

    # Filter out very short diarization segments
    diarize_segments = diarize_segments.copy()
    diarize_segments["duration"] = diarize_segments["end"] - diarize_segments["start"]
    original_count = len(diarize_segments)
    diarize_segments = diarize_segments[
        diarize_segments["duration"] >= min_segment_duration
    ].copy()
    filtered_count = len(diarize_segments)
    log_debug(
        f"Filtered out {original_count - filtered_count} diarization segments "
        f"< {min_segment_duration}s"
    )

    output_lines = []

    for seg in segments:
        seg_start = seg.get("start", None)
        seg_end = seg.get("end", None)
        seg_text = seg.get("text", "").strip()
        seg_words = seg.get("words", [])

        if seg_start is None or seg_end is None or not seg_text:
            continue

        # Find all diarization segments that overlap
        overlapping_dia = []
        for _, dia_row in diarize_segments.iterrows():
            dia_start = dia_row["start"]
            dia_end = dia_row["end"]

            if dia_end > seg_start and dia_start < seg_end:
                overlapping_dia.append(
                    {"start": dia_start, "end": dia_end, "speaker": dia_row["speaker"]}
                )

        if not overlapping_dia:
            output_lines.append(
                {"start": seg_start, "speaker": "UNKNOWN", "text": seg_text}
            )
            log_warning(f"No diarization overlap for segment at {seg_start:.2f}s")
            continue

        overlapping_dia.sort(key=lambda x: x["start"])

        # Split text based on word timings and diarization boundaries
        if seg_words:
            for dia in overlapping_dia:
                dia_start = dia["start"]
                dia_end = dia["end"]
                speaker = dia["speaker"]

                words_in_dia = []
                for word in seg_words:
                    if "start" not in word or "end" not in word:
                        continue

                    word_start = word["start"]
                    word_end = word["end"]
                    word_text = word.get("word", "").strip()

                    overlap_start = max(dia_start, word_start)
                    overlap_end = min(dia_end, word_end)
                    overlap = max(0, overlap_end - overlap_start)
                    word_duration = word_end - word_start

                    if overlap > word_duration * 0.5:
                        words_in_dia.append(word_text)

                if words_in_dia:
                    text = " ".join(words_in_dia)
                    output_lines.append(
                        {"start": dia_start, "speaker": speaker, "text": text}
                    )
        else:
            best_speaker = max(
                overlapping_dia,
                key=lambda x: min(x["end"], seg_end) - max(x["start"], seg_start),
            )["speaker"]
            output_lines.append(
                {"start": seg_start, "speaker": best_speaker, "text": seg_text}
            )

    log_debug(f"Created {len(output_lines)} output segments (before merging)")

    # Merge consecutive same-speaker segments
    merged_lines = []
    for line in output_lines:
        if merged_lines and merged_lines[-1]["speaker"] == line["speaker"]:
            merged_lines[-1]["text"] = merged_lines[-1]["text"] + " " + line["text"]
        else:
            merged_lines.append(line)

    log_debug(
        f"After merging consecutive same-speaker: {len(merged_lines)} output segments"
    )

    # Write to file
    with open(output_file, "w", encoding="utf-8") as f:
        for line in merged_lines:
            timestamp_prefix = (
                f"{format_timestamp(line['start'])} " if include_timestamps else ""
            )
            f.write(f'{timestamp_prefix}{line["speaker"]}: "{line["text"]}"\n')

    log_info(f"Transcription exported (sentence-splitting) to: {output_file}")
    print(f"  Total speaker turns: {len(merged_lines)}")

    if merged_lines:
        speakers = set(line["speaker"] for line in merged_lines)
        print(f"  Speakers in output: {sorted(speakers)}")
        for speaker in sorted(speakers):
            count = sum(1 for line in merged_lines if line["speaker"] == speaker)
            print(f"    {speaker}: {count} turns")


def export_to_text_segment_based(
    segments,
    diarize_segments,
    output_file="transcription_output.txt",
    include_timestamps=False,
):
    """
    Export transcription respecting raw diarization segment timing.

    Better for rapid speaker exchanges (interviews, quick back-and-forth).

    Args:
        segments: List of transcription segments with words
        diarize_segments: DataFrame with raw diarization timing
        output_file: Path to output file
        include_timestamps: If True, include timestamps
    """
    log_debug("Starting segment-based export...")
    log_debug(f"Total diarization segments: {len(diarize_segments)}")

    # Filter out very short segments (using global config)
    diarize_segments["duration"] = diarize_segments["end"] - diarize_segments["start"]
    original_count = len(diarize_segments)
    diarize_segments = diarize_segments[
        diarize_segments["duration"] >= MIN_SEGMENT_DURATION
    ].copy()
    diarize_segments = diarize_segments.drop("duration", axis=1)
    filtered_count = len(diarize_segments)
    log_debug(
        f"Filtered out {original_count - filtered_count} segments "
        f"shorter than {MIN_SEGMENT_DURATION}s"
    )

    # Assign each word to its best matching diarization segment
    word_to_segment = {}

    for seg in segments:
        for word in seg.get("words", []):
            if "start" not in word or "end" not in word:
                continue

            word_start = word["start"]
            word_end = word["end"]
            word_text = word.get("word", "").strip()
            word_key = (word_start, word_text)

            best_speaker = None
            best_overlap = 0
            best_dia_start = None

            for _, dia_row in diarize_segments.iterrows():
                dia_start = dia_row["start"]
                dia_end = dia_row["end"]
                speaker = dia_row["speaker"]

                overlap_start = max(dia_start, word_start)
                overlap_end = min(dia_end, word_end)
                overlap = max(0, overlap_end - overlap_start)

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = speaker
                    best_dia_start = dia_start

            if best_speaker is not None and best_overlap > 0:
                word_to_segment[word_key] = (best_speaker, best_dia_start)

    log_debug(f"Assigned {len(word_to_segment)} words to diarization segments")

    # Group words by their assigned diarization segment
    segment_words = {}

    for word_key, (speaker, dia_start) in word_to_segment.items():
        seg_key = (dia_start, speaker)
        if seg_key not in segment_words:
            segment_words[seg_key] = []
        word_start, word_text = word_key
        segment_words[seg_key].append((word_start, word_text))

    # Build output segments preserving diarization order
    output_segments = []

    for _, dia_row in diarize_segments.iterrows():
        dia_start = dia_row["start"]
        speaker = dia_row["speaker"]
        seg_key = (dia_start, speaker)

        if seg_key in segment_words:
            words_list = segment_words[seg_key]
            words_list.sort(key=lambda x: x[0])
            text = " ".join([w[1] for w in words_list])

            if text.strip():
                output_segments.append((dia_start, speaker, text))

    log_debug(f"Created {len(output_segments)} output segments (before merging)")

    # Merge consecutive same-speaker segments
    merged_segments = []
    for start, speaker, text in output_segments:
        if merged_segments and merged_segments[-1][1] == speaker:
            prev_start, prev_speaker, prev_text = merged_segments[-1]
            merged_segments[-1] = (prev_start, prev_speaker, prev_text + " " + text)
        else:
            merged_segments.append((start, speaker, text))

    output_segments = merged_segments
    log_debug(
        f"After merging consecutive same-speaker: {len(output_segments)} output segments"
    )

    # Write to file
    with open(output_file, "w", encoding="utf-8") as f:
        for start, speaker, text in output_segments:
            timestamp_prefix = (
                f"{format_timestamp(start)} " if include_timestamps else ""
            )
            f.write(f'{timestamp_prefix}{speaker}: "{text}"\n')

    log_info(f"Transcription exported (segment-based) to: {output_file}")
    print(f"  Total speaker turns: {len(output_segments)}")


def export_to_text(
    segments, output_file="transcription_output.txt", include_timestamps=False
):
    """
    Export transcription with speaker labels using word-level information.

    Args:
        segments: List of segments with words and speaker information
        output_file: Path to output file
        include_timestamps: If True, include timestamps
    """
    # Debug speaker information
    all_speakers = set()
    for segment in segments:
        words = segment.get("words", [])
        for word_info in words:
            if "speaker" in word_info:
                all_speakers.add(word_info.get("speaker"))

    log_debug("Export function analysis:")
    log_debug(f"Total segments to export: {len(segments)}")
    log_debug(f"Speakers found in word-level data: {sorted(all_speakers)}")

    with open(output_file, "w", encoding="utf-8") as f:
        current_speaker = None
        current_words = []
        current_start_time = None
        speaker_turns_written = {}

        for segment in segments:
            words = segment.get("words", [])

            if not words or "speaker" not in words[0]:
                speaker = segment.get("speaker", "UNKNOWN")
                text = segment.get("text", "").strip()

                if current_speaker is not None and speaker != current_speaker:
                    if current_words:
                        timestamp_prefix = (
                            f"{format_timestamp(current_start_time)} "
                            if include_timestamps and current_start_time is not None
                            else ""
                        )
                        f.write(
                            f'{timestamp_prefix}{current_speaker}: "{" ".join(current_words)}"\n'
                        )
                        speaker_turns_written[current_speaker] = (
                            speaker_turns_written.get(current_speaker, 0) + 1
                        )
                    current_words = []
                    current_start_time = segment.get("start")

                if current_speaker is None:
                    current_start_time = segment.get("start")

                current_speaker = speaker
                if text:
                    current_words.append(text)
            else:
                for word_info in words:
                    speaker = word_info.get("speaker", "UNKNOWN")
                    word = word_info.get("word", "").strip()
                    word_start = word_info.get("start")

                    if current_speaker is not None and speaker != current_speaker:
                        if current_words:
                            timestamp_prefix = (
                                f"{format_timestamp(current_start_time)} "
                                if include_timestamps and current_start_time is not None
                                else ""
                            )
                            f.write(
                                f'{timestamp_prefix}{current_speaker}: "{" ".join(current_words)}"\n'
                            )
                            speaker_turns_written[current_speaker] = (
                                speaker_turns_written.get(current_speaker, 0) + 1
                            )
                        current_words = []
                        current_start_time = word_start

                    if current_speaker is None:
                        current_start_time = word_start

                    current_speaker = speaker
                    if word:
                        current_words.append(word)

        # Write the last speaker's line
        if current_speaker is not None and current_words:
            timestamp_prefix = (
                f"{format_timestamp(current_start_time)} "
                if include_timestamps and current_start_time is not None
                else ""
            )
            f.write(
                f'{timestamp_prefix}{current_speaker}: "{" ".join(current_words)}"\n'
            )
            speaker_turns_written[current_speaker] = (
                speaker_turns_written.get(current_speaker, 0) + 1
            )

    log_debug(f"Speaker turns written to file: {speaker_turns_written}")
    log_info(f"Transcription exported to: {output_file}")


def export_to_plain_text(final_output, output_file="transcription_plain.txt"):
    """
    Export plain text transcript without speaker labels.

    Args:
        final_output: List of dicts with 'text' keys
        output_file: Path to output file
    """
    log_debug("Exporting plain text (no speaker labels)...")

    with open(output_file, "w", encoding="utf-8") as f:
        for line in final_output:
            f.write(f"{line['text']}\n")

    log_info(f"Plain text exported to: {output_file}")


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================


def parse_transcription_file(filepath):
    """
    Parse a transcription file in format: SPEAKER_XX: "text"
    Returns list of tuples: [(speaker, text), ...]
    """
    turns = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            match = re.match(r'(SPEAKER_\d+|UNKNOWN):\s*"(.+)"', line)
            if match:
                speaker = match.group(1)
                text = match.group(2).strip()
                turns.append((speaker, text))

    return turns


def normalize_text(text):
    """Normalize text for comparison: lowercase, remove extra spaces, punctuation"""
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = " ".join(text.split())
    return text


def calculate_text_similarity(text1, text2):
    """Calculate similarity between two text strings (0-1)"""
    norm1 = normalize_text(text1)
    norm2 = normalize_text(text2)
    return SequenceMatcher(None, norm1, norm2).ratio()


def align_turns(output_turns, gold_turns):
    """
    Align output turns with gold standard turns based on text similarity.
    Returns list of (output_turn, gold_turn, similarity) tuples.
    """
    alignments = []
    used_gold = set()

    for out_speaker, out_text in output_turns:
        best_match = None
        best_similarity = 0
        best_idx = -1

        for idx, (gold_speaker, gold_text) in enumerate(gold_turns):
            if idx in used_gold:
                continue

            similarity = calculate_text_similarity(out_text, gold_text)
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = (gold_speaker, gold_text)
                best_idx = idx

        if best_match and best_similarity > 0.3:
            used_gold.add(best_idx)
            alignments.append(((out_speaker, out_text), best_match, best_similarity))
        else:
            alignments.append(((out_speaker, out_text), None, 0))

    return alignments


def evaluate_transcription(output_file, gold_file):
    """
    Evaluate transcription output against gold standard.

    Returns dict with metrics:
    - speaker_accuracy: % of turns with correct speaker
    - text_similarity: average text similarity (0-1)
    - turn_count_accuracy: ratio of turn counts
    - detailed_results: list of per-turn comparisons
    """
    output_turns = parse_transcription_file(output_file)
    gold_turns = parse_transcription_file(gold_file)

    log_debug(f"Output turns: {len(output_turns)}")
    log_debug(f"Gold turns: {len(gold_turns)}")

    alignments = align_turns(output_turns, gold_turns)

    correct_speakers = 0
    total_aligned = 0
    total_text_similarity = 0
    detailed_results = []

    for (out_speaker, out_text), gold_match, similarity in alignments:
        if gold_match:
            gold_speaker, gold_text = gold_match
            total_aligned += 1
            total_text_similarity += similarity

            speaker_correct = out_speaker == gold_speaker
            if speaker_correct:
                correct_speakers += 1

            detailed_results.append(
                {
                    "output_speaker": out_speaker,
                    "gold_speaker": gold_speaker,
                    "output_text": out_text,
                    "gold_text": gold_text,
                    "text_similarity": similarity,
                    "speaker_correct": speaker_correct,
                }
            )
        else:
            detailed_results.append(
                {
                    "output_speaker": out_speaker,
                    "gold_speaker": None,
                    "output_text": out_text,
                    "gold_text": None,
                    "text_similarity": 0,
                    "speaker_correct": False,
                }
            )

    speaker_accuracy = correct_speakers / total_aligned if total_aligned > 0 else 0
    avg_text_similarity = (
        total_text_similarity / total_aligned if total_aligned > 0 else 0
    )
    turn_count_ratio = len(output_turns) / len(gold_turns) if len(gold_turns) > 0 else 0

    return {
        "speaker_accuracy": speaker_accuracy,
        "text_similarity": avg_text_similarity,
        "turn_count_ratio": turn_count_ratio,
        "output_turn_count": len(output_turns),
        "gold_turn_count": len(gold_turns),
        "aligned_turns": total_aligned,
        "detailed_results": detailed_results,
    }


def print_evaluation_report(results):
    """Print a formatted evaluation report"""
    log_section("EVALUATION REPORT")

    print("\nOVERALL METRICS:")
    print(f"  Speaker Accuracy:     {results['speaker_accuracy']:.1%}")
    print(f"  Text Similarity:      {results['text_similarity']:.1%}")
    print(f"  Turn Count (output):  {results['output_turn_count']}")
    print(f"  Turn Count (gold):    {results['gold_turn_count']}")
    print(f"  Turn Count Ratio:     {results['turn_count_ratio']:.2f}")
    print(f"  Aligned Turns:        {results['aligned_turns']}")

    print("\nDETAILED TURN-BY-TURN COMPARISON:")
    print("-" * 80)

    for idx, result in enumerate(results["detailed_results"][:20], 1):
        print(
            f"\n[{idx}] {'✓' if result['speaker_correct'] else '✗'} "
            f"Text Similarity: {result['text_similarity']:.1%}"
        )

        out_text = result["output_text"][:60]
        out_text += "..." if len(result["output_text"]) > 60 else ""
        print(f'  OUTPUT: {result["output_speaker"]}: "{out_text}"')

        if result["gold_speaker"]:
            gold_text = result["gold_text"][:60]
            gold_text += "..." if len(result["gold_text"]) > 60 else ""
            print(f'  GOLD:   {result["gold_speaker"]}: "{gold_text}"')
        else:
            print("  GOLD:   [No matching turn found]")

    if len(results["detailed_results"]) > 20:
        print(f"\n  ... and {len(results['detailed_results']) - 20} more turns")

    print("\n" + "=" * 80)

    combined_score = (
        results["speaker_accuracy"] * 0.5
        + results["text_similarity"] * 0.3
        + min(results["turn_count_ratio"], 1.0) * 0.2
    )

    print(f"\nCOMBINED SCORE: {combined_score:.1%}")
    print("  (50% speaker accuracy + 30% text similarity + 20% turn count)")


# =============================================================================
# MAIN PROCESSING
# =============================================================================


def process_single_file(
    audio_file, whisper_model, diarize_model, output_filename=None, evaluate_gold=None
):
    """
    Process a single audio file.

    Args:
        audio_file: Path to audio file
        whisper_model: Loaded Whisper model
        diarize_model: Loaded diarization model
        output_filename: Optional custom output filename
        evaluate_gold: Optional path to gold standard for evaluation

    Returns:
        output_filename if successful, None if error
    """
    rel_path = os.path.basename(audio_file)
    log_section(f"Processing file: {rel_path}")

    if not os.path.exists(audio_file):
        log_warning(f"File not found: {audio_file}")
        return None

    try:
        # Load audio
        print("\n[1/4] Loading audio...")
        audio = whisperx.load_audio(audio_file)
        log_info("Audio loaded")

        # Transcribe
        print("\n[2/4] Transcribing...")
        result = transcribe_with_auto_batch_size(
            whisper_model,
            audio,
            initial_batch_size=INITIAL_BATCH_SIZE,
            chunk_size=VAD_CHUNK_SIZE,
        )
        print(f"Detected language: {result.get('language', 'unknown')}")
        print(f"Number of segments: {len(result.get('segments', []))}")
        cleanup_gpu_memory()

        # Align transcription
        print("\n[3/4] Aligning transcription...")
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"], device=DEVICE
        )
        result = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            DEVICE,
            return_char_alignments=True,
        )
        log_info("Alignment complete")

        total_words = sum(len(seg.get("words", [])) for seg in result["segments"])
        aligned_words = sum(
            len([w for w in seg.get("words", []) if "start" in w and "end" in w])
            for seg in result["segments"]
        )
        print(
            f"  Words aligned: {aligned_words}/{total_words} "
            f"({100 * aligned_words / max(total_words, 1):.1f}%)"
        )

        del model_a
        del metadata
        cleanup_gpu_memory()

        # Perform diarization
        print("\n[4/4] Performing speaker diarization...")
        if NUM_SPEAKERS is not None:
            diarize_segments = diarize_model(audio, num_speakers=NUM_SPEAKERS)
        else:
            diarize_segments = diarize_model(
                audio, min_speakers=MIN_SPEAKERS, max_speakers=MAX_SPEAKERS
            )

        print("\n[Normalization] Normalizing speaker labels...")
        diarize_segments = normalize_speaker_labels(diarize_segments)

        log_debug("Raw diarization segments:")
        log_debug(f"Total segments: {len(diarize_segments)}")
        print("\nSpeaker segments (start -> end: speaker):")
        for idx, row in diarize_segments.iterrows():
            print(
                f"  {row['start']:.2f}s -> {row['end']:.2f}s: {row['speaker']} "
                f"(duration: {row['end'] - row['start']:.2f}s)"
            )

        unique_speakers = diarize_segments["speaker"].unique().tolist()
        print(f"\nUnique speakers detected: {unique_speakers}")
        print(f"Number of unique speakers: {diarize_segments['speaker'].nunique()}")

        print("\nSpeaking time per speaker:")
        for speaker in unique_speakers:
            speaker_time = (
                diarize_segments[diarize_segments["speaker"] == speaker]["end"].sum()
                - diarize_segments[diarize_segments["speaker"] == speaker][
                    "start"
                ].sum()
            )
            total_duration = audio.shape[0] / 16000
            percentage = (
                (speaker_time / total_duration) * 100 if total_duration > 0 else 0
            )
            print(f"  {speaker}: {speaker_time:.1f}s ({percentage:.1f}%)")

        # Assign speakers to words
        result = whisperx.assign_word_speakers(
            diarize_segments,
            result,
            fill_nearest=not USE_CONSERVATIVE_ASSIGNMENT,
        )
        log_info("Speaker assignment complete")

        total_words_in_result = sum(
            len(seg.get("words", [])) for seg in result["segments"]
        )
        words_with_speakers = sum(
            len([w for w in seg.get("words", []) if "speaker" in w])
            for seg in result["segments"]
        )
        print(
            f"  Words with speaker labels: {words_with_speakers}/{total_words_in_result} "
            f"({100 * words_with_speakers / max(total_words_in_result, 1):.1f}%)"
        )

        word_level_speakers = set()
        for seg in result["segments"]:
            for word in seg.get("words", []):
                if "speaker" in word:
                    word_level_speakers.add(word["speaker"])
        print(f"  Speakers in word assignments: {sorted(word_level_speakers)}")

        speaker_word_counts = {}
        for seg in result["segments"]:
            for word in seg.get("words", []):
                if "speaker" in word:
                    spk = word["speaker"]
                    speaker_word_counts[spk] = speaker_word_counts.get(spk, 0) + 1
        print(f"  Word count per speaker: {speaker_word_counts}")

        diarization_speakers = set(unique_speakers)
        if word_level_speakers != diarization_speakers:
            missing_speakers = diarization_speakers - word_level_speakers
            if missing_speakers:
                log_warning(
                    f"Speakers detected but not assigned to any words: {sorted(missing_speakers)}"
                )
                print("     This usually happens when:")
                print("     1. Speaker segments are very short (<0.5s)")
                print("     2. Speaker segments don't overlap with word timings")
                print("     3. Word alignment timing is imprecise")

        # Export results
        print("\n[Export] Saving transcription...")
        if output_filename is None:
            output_filename = audio_file.replace(".mp4", "_transcription.txt")
        print(f"\n[Export] Using export method: {EXPORT_METHOD}")

        if EXPORT_METHOD == "robust":
            export_to_text_robust(
                result["segments"],
                diarize_segments,
                output_filename,
                include_timestamps=False,
                min_segment_duration=MIN_DIARIZATION_SEGMENT,
            )
        elif EXPORT_METHOD == "sentence":
            export_to_text_sentence_based(
                result["segments"],
                diarize_segments,
                output_filename,
                include_timestamps=False,
                min_segment_duration=MIN_DIARIZATION_SEGMENT,
            )
        elif EXPORT_METHOD == "segment":
            export_to_text_segment_based(
                result["segments"],
                diarize_segments,
                output_filename,
                include_timestamps=False,
            )
        else:  # word
            export_to_text(
                result["segments"], output_filename, include_timestamps=False
            )

        # Export plain text version
        plain_output_filename = output_filename.replace(
            "_transcription.txt", "_plain.txt"
        )
        print("\n[Export] Creating plain text version...")

        try:
            with open(output_filename, "r", encoding="utf-8") as f:
                lines = f.readlines()

            plain_lines = []
            for line in lines:
                match = re.search(r':\s*"(.+)"', line)
                if match:
                    plain_lines.append({"text": match.group(1)})

            if plain_lines:
                export_to_plain_text(plain_lines, plain_output_filename)
            else:
                log_warning("Could not extract plain text from speaker transcript")
        except Exception as e:
            log_warning(f"Failed to create plain text version: {e}")

        # Clean up
        del audio
        del result
        del diarize_segments
        cleanup_gpu_memory()

        log_info(f"Successfully processed {rel_path}")

        # Evaluate if gold standard provided
        if evaluate_gold and os.path.exists(evaluate_gold):
            print("\n")
            log_section("EVALUATING AGAINST GOLD STANDARD")
            results = evaluate_transcription(output_filename, evaluate_gold)
            print_evaluation_report(results)

        return output_filename

    except Exception as e:
        log_error(f"Error processing {rel_path}: {str(e)}")
        print(f"   Full path: {audio_file}")
        cleanup_gpu_memory()
        return None


def main():
    """Main processing function."""

    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Interview Transcription Pipeline with Speaker Diarization"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help=f"Process only the test file ({TEST_FILE})",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate output against gold standard (requires --test)",
    )
    parser.add_argument(
        "--file",
        type=str,
        help="Process a specific file (alternative to --test)",
    )
    parser.add_argument(
        "--gold",
        type=str,
        help="Gold standard file for evaluation (use with --file)",
    )
    args = parser.parse_args()

    log_section("CONFIGURATION")
    print(f"Export Method: {EXPORT_METHOD}")
    print(f"Quality Mode: {QUALITY_MODE}")
    print(f"VAD Method: {'Silero' if USE_SILERO_VAD else 'Pyannote'}")
    print(f"Chunk Size: {VAD_CHUNK_SIZE}s")
    print(f"Min Diarization Segment: {MIN_DIARIZATION_SEGMENT}s")

    if args.test:
        print("\nTEST MODE: Processing single test file")
        print(f"  Test file: {TEST_FILE}")
        if args.evaluate:
            print(f"  Gold standard: {GOLD_STANDARD_FILE}")
    elif args.file:
        print(f"\nSINGLE FILE MODE: Processing {args.file}")
        if args.gold:
            print(f"  Gold standard: {args.gold}")

    # Load models
    print("\nLoading Whisper model...")

    if USE_SILERO_VAD:
        vad_onset = 0.5 if QUALITY_MODE == "max_quality" else 0.3
        vad_method = "silero"
        vad_options = {"vad_onset": vad_onset, "chunk_size": VAD_CHUNK_SIZE}
        print(f"  Using Silero VAD (onset={vad_onset}, chunk={VAD_CHUNK_SIZE}s)")
    else:
        vad_method = "pyannote"
        vad_options = {
            "vad_onset": PYANNOTE_VAD_ONSET,
            "vad_offset": PYANNOTE_VAD_OFFSET,
        }
        print(f"  Using Pyannote VAD (chunk={VAD_CHUNK_SIZE}s)")

    whisper_model = whisperx.load_model(
        "large-v3",
        DEVICE,
        compute_type=COMPUTE_TYPE,
        download_root=MODEL_DIR,
        language=LANGUAGE,
        vad_method=vad_method,
        vad_options=vad_options,
    )
    log_info("Whisper model loaded")

    print("\nLoading diarization model...")
    diarize_model = DiarizationPipeline(
        model_name="pyannote/speaker-diarization-community-1",
        use_auth_token=HF_TOKEN,
        device=DEVICE,
    )
    log_info("Diarization model loaded")

    # Determine which files to process
    if args.test:
        # Test mode - process single test file
        audio_files = [TEST_FILE]
        evaluate_gold = GOLD_STANDARD_FILE if args.evaluate else None
    elif args.file:
        # Single file mode
        audio_files = [args.file]
        evaluate_gold = args.gold
    else:
        # Batch mode - find all audio files
        print("\nScanning for audio files...")
        audio_files = []
        for root, dirs, files in os.walk(AUDIO_DIR):
            for file in files:
                if file.endswith(".mp4"):
                    full_path = os.path.join(root, file)
                    audio_files.append(full_path)
        evaluate_gold = None

    print(f"Found {len(audio_files)} audio file(s) to process")
    if audio_files and not (args.test or args.file):
        print("\nFiles to process:")
        for i, path in enumerate(audio_files, 1):
            rel_path = os.path.relpath(path, AUDIO_DIR)
            print(f"  {i}. {rel_path}")

    # Process each file
    for audio_file in audio_files:
        result = process_single_file(
            audio_file, whisper_model, diarize_model, evaluate_gold=evaluate_gold
        )
        if result is None and not (args.test or args.file):
            print("→ Continuing with next file...")
            continue

    if not audio_files:
        log_warning("No .mp4 files found in directory tree.")
        print(f"   Search directory: {AUDIO_DIR}")

    log_section("All files processed!")

    # Final cleanup
    del whisper_model
    del diarize_model
    cleanup_gpu_memory()


if __name__ == "__main__":
    main()
