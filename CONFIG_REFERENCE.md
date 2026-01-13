# Configuration Reference

Quick reference for all configurable parameters in `main.py` (lines 27-78).

## Essential Settings

```python
# Language Configuration
LANGUAGE = "nl"                       # Language code (en, nl, de, fr, etc.)

# Export Method - How to handle word alignment
EXPORT_METHOD = "robust"              # robust, sentence, segment, word

# Quality Mode - Balance between transcript quality and speaker accuracy
QUALITY_MODE = "balanced"             # balanced, max_quality, max_accuracy

# VAD Method - Voice Activity Detection
USE_SILERO_VAD = True                 # True=Silero (interviews), False=Pyannote

# Pyannote VAD Parameters (only when USE_SILERO_VAD = False)
PYANNOTE_VAD_ONSET = 0.5              # Speech detection threshold (0.0-1.0)
PYANNOTE_VAD_OFFSET = 0.25            # End of speech threshold (0.0-1.0)

# Speaker Configuration - Most important for accuracy
NUM_SPEAKERS = None                   # Set to exact number (e.g., 2) or None
MIN_SPEAKERS = 2                      # Used when NUM_SPEAKERS is None
MAX_SPEAKERS = 3                      # Used when NUM_SPEAKERS is None

# Segment Filtering
MIN_SEGMENT_DURATION = 0.3            # Minimum segment duration (seconds)

# Device Configuration
DEVICE = "cuda"                       # cuda or cpu
COMPUTE_TYPE = "float16"              # float16, float32, or int8
```

## Export Methods

| Method | Use Case | How It Works |
|--------|----------|--------------|
| `robust` ⭐ | General use, word alignment errors | Uses sentence-level timing, bypasses problematic word timings |
| `sentence` | Clean audio | Splits sentences using word timings |
| `segment` | Rapid speaker changes | Groups words by diarization segments |
| `word` | Simple cases | Built-in WhisperX word-level assignment |

**Recommendation:** Start with `robust` - it handles word alignment errors that commonly occur when words are incorrectly timestamped (e.g., single word spanning 5+ seconds).

## Quality Modes

| Mode | VAD Chunk | Min Segment | Segments | Transcript | Speakers |
|------|-----------|-------------|----------|------------|----------|
| `balanced` ⭐ | 20s | 1.0s | 15-25 | Good | Good |
| `max_quality` | 20s | 1.5s | 8-15 | Excellent | Fair |
| `max_accuracy` | 5s | 0.7s | 25-35 | Good | Excellent |

**What these parameters do:**
- **VAD Chunk Size**: Maximum length of speech segments before Whisper processing. Smaller = more segments = better speaker separation.
- **Min Segment**: Filters out diarization segments shorter than this (reduces false speaker detections).

## VAD Configuration

```python
USE_SILERO_VAD = True                 # Silero vs Pyannote
```

| VAD | Best For | Segment Count | Characteristics |
|-----|----------|---------------|-----------------|
| **Silero** ⭐ | Multi-speaker interviews | 20-30 | Faster, shorter segments (5-7s avg) |
| **Pyannote** | Single speaker content | 4-8 | Longer segments (20-25s avg) |

**Critical Insight:** The `chunk_size` parameter controls how aggressively VAD segments are merged. For interviews, use Silero with `VAD_CHUNK_SIZE = 5-10` to prevent over-merging.

**Example Impact:**
- Pyannote (chunk_size=30): 4 segments of 25s each
- Silero (chunk_size=5): 26 segments of 4s each

This difference is crucial for accurate speaker assignment in multi-speaker content.

## Diarization Configuration

```python
# Option 1: Set exact speaker count (recommended if known)
NUM_SPEAKERS = 2                      # Set to exact number or None
# Option 2: Use min/max range (if NUM_SPEAKERS is None)
MIN_SPEAKERS = 2                      # Minimum number of speakers
MAX_SPEAKERS = 3                      # Maximum number of speakers
```

**When to use what:**
- **Known speaker count**: Set `NUM_SPEAKERS = 2` (most accurate, prevents false detections)
- **Unknown count**: Set `NUM_SPEAKERS = None` and use `MIN_SPEAKERS = 2, MAX_SPEAKERS = 3`
- **Variable speakers**: Use min/max with narrow range (e.g., 2-3) for best results

**Important:** If `NUM_SPEAKERS` is set to a number (not None), the MIN_SPEAKERS and MAX_SPEAKERS are ignored.

**Why exact count matters:** Prevents spurious micro-segments (<0.5s) from being detected as additional speakers.

## Speaker Assignment Strategy

```python
USE_CONSERVATIVE_ASSIGNMENT = False   # fill_nearest behavior
```

| Setting | Behavior | Best For |
|---------|----------|----------|
| `False` (default) | Assigns speakers even in gaps using nearest | Continuous speech, fewer changes |
| `True` | Only assigns with direct overlap | Rapid exchanges, interviews |

## Advanced Settings

```python
LANGUAGE = "nl"                       # Transcription language code
INITIAL_BATCH_SIZE = 16               # Auto-reduces on OOM
MODEL_DIR = "path/"                   # Model cache location
AUDIO_DIR = "audio"                   # Batch processing directory
MIN_SEGMENT_DURATION = 0.3            # Minimum diarization segment (seconds)

# Pyannote VAD Parameters (only if USE_SILERO_VAD = False)
PYANNOTE_VAD_ONSET = 0.5              # Speech detection threshold
PYANNOTE_VAD_OFFSET = 0.25            # End of speech threshold

# Test Configuration
TEST_FILE = "test/multiple-speakers-16k.wav"
GOLD_STANDARD_FILE = "test/1.mp4_transcription_gold.txt"
```

## Common Configurations

### Interview with 2 Speakers (Default)
```python
LANGUAGE = "nl"                       # or your language
EXPORT_METHOD = "robust"
QUALITY_MODE = "balanced"
USE_SILERO_VAD = True
NUM_SPEAKERS = 2                      # Exact count
MIN_SPEAKERS = None                   # Not used
MAX_SPEAKERS = None                   # Not used
VAD_CHUNK_SIZE = 10
MIN_DIARIZATION_SEGMENT = 1.0
MIN_SEGMENT_DURATION = 0.3
```
**Expected:** 15-25 segments, 85%+ speaker accuracy

### Rapid Exchanges
```python
LANGUAGE = "nl"
EXPORT_METHOD = "robust"
QUALITY_MODE = "max_accuracy"
USE_SILERO_VAD = True
NUM_SPEAKERS = 2                      # Exact count
VAD_CHUNK_SIZE = 5
MIN_DIARIZATION_SEGMENT = 0.7
MIN_SEGMENT_DURATION = 0.3
USE_CONSERVATIVE_ASSIGNMENT = True
```
**Expected:** 25-35 segments, 90%+ speaker accuracy

### Single Speaker / Lecture
```python
LANGUAGE = "en"
EXPORT_METHOD = "robust"
QUALITY_MODE = "max_quality"
USE_SILERO_VAD = False
PYANNOTE_VAD_ONSET = 0.5
PYANNOTE_VAD_OFFSET = 0.25
NUM_SPEAKERS = 1                      # Exact count
VAD_CHUNK_SIZE = 20
MIN_DIARIZATION_SEGMENT = 1.5
MIN_SEGMENT_DURATION = 0.5
```
**Expected:** 8-15 segments, excellent transcript quality

### Low Memory System
```python
DEVICE = "cuda"
COMPUTE_TYPE = "int8"                 # Lower precision
INITIAL_BATCH_SIZE = 8                # Smaller batches
QUALITY_MODE = "max_quality"          # Fewer segments
NUM_SPEAKERS = 2                      # Use exact count
MIN_SEGMENT_DURATION = 0.5            # Filter more segments
```
**Memory:** ~6GB GPU instead of ~10GB

### Unknown Speaker Count
```python
LANGUAGE = "en"
EXPORT_METHOD = "robust"
QUALITY_MODE = "balanced"
USE_SILERO_VAD = True
NUM_SPEAKERS = None                   # Use min/max instead
MIN_SPEAKERS = 2
MAX_SPEAKERS = 4
```
**Expected:** Variable results, less accurate than exact count

## Troubleshooting Guide

### Problem: Too Many Segments (>35)
**Symptoms:** Fragmented turns, 1-2 word segments

**Solutions:**
```python
VAD_CHUNK_SIZE = 15                   # Increase (more merging)
MIN_DIARIZATION_SEGMENT = 1.5         # Increase (filter more)
QUALITY_MODE = "max_quality"
```

### Problem: Too Few Segments (<10)
**Symptoms:** Long merged turns, speakers combined

**Solutions:**
```python
VAD_CHUNK_SIZE = 5                    # Decrease (less merging)
MIN_DIARIZATION_SEGMENT = 0.5         # Decrease (keep more)
QUALITY_MODE = "max_accuracy"
USE_SILERO_VAD = True
```

### Problem: Poor Speaker Accuracy (<60%)
**Symptoms:** Wrong speaker labels, speakers mixed

**Solutions:**
```python
NUM_SPEAKERS = 2                      # Set exact count (not None)
USE_CONSERVATIVE_ASSIGNMENT = True
QUALITY_MODE = "max_accuracy"
MIN_SEGMENT_DURATION = 0.5            # Filter more segments
EXPORT_METHOD = "segment"             # Try different method
```

### Problem: Poor Text Quality (<70% similarity)
**Symptoms:** Incorrect transcription, missing words

**Solutions:**
```python
QUALITY_MODE = "max_quality"
EXPORT_METHOD = "robust"
# Check audio quality and language setting
```

### Problem: Out of Memory
**Solutions:**
```python
COMPUTE_TYPE = "int8"
INITIAL_BATCH_SIZE = 4
QUALITY_MODE = "max_quality"
```

## Parameter Tuning Workflow

```bash
# 1. Start with defaults
python main.py --test --evaluate

# 2. If turn count wrong, adjust VAD_CHUNK_SIZE
# Too many turns → increase (10-20)
# Too few turns → decrease (3-7)

# 3. If speaker accuracy low, set exact NUM_SPEAKERS
NUM_SPEAKERS = 2  # Your actual count

# 4. If still issues, try different EXPORT_METHOD
# robust → segment → sentence

# 5. Re-test after each change
python main.py --test --evaluate
```

## Technical Details

### VAD Chunk Size Explained

The `chunk_size` parameter controls post-detection merging:

1. VAD detects speech segments
2. Adjacent segments closer than `chunk_size` are merged
3. Result: Fewer, longer segments with larger chunk_size

**Critical for multi-speaker:** Use small chunk_size (5-10s) to prevent merging separate speaker turns.

### Word Alignment Errors

Whisper generates text but not precise word timings. WhisperX uses forced alignment which can fail:

**Common Error:**
```
Word: "gebruikt"
Expected: [2.5s - 2.9s] = 0.4s
Actual:   [2.5s - 8.2s] = 5.7s  ❌
```

**Solution:** Use `EXPORT_METHOD = "robust"` which ignores word-level timing and uses sentence-level instead.

### Speaker Label Normalization

The pipeline automatically normalizes labels so `SPEAKER_00` is always the first speaker chronologically. This may differ from your gold standard if it uses a different convention.

## Environment Variables

```bash
# Recommended setup in ~/.bashrc or ~/.zshrc
export HF_TOKEN="your_huggingface_token"
export AUDIO_DIR="/path/to/your/audio/files"
```

Then in `main.py`:
```python
HF_TOKEN = os.getenv("HF_TOKEN")
AUDIO_DIR = os.getenv("AUDIO_DIR", "/default/path")
```

**Security:** Never commit tokens to version control.

## Model Information

### Whisper Model
- **Version**: `large-v3`
- **Language**: Configurable via `LANGUAGE` parameter
  - Examples: `"en"` (English), `"nl"` (Dutch), `"de"` (German), `"fr"` (French)
- **Size**: ~3GB download
- **First run**: Downloads models (slow), subsequent runs use cache

### Diarization Model
- **Version**: `pyannote/speaker-diarization-community-1`
- **Accuracy**: 6-12% better than older 3.1 version
- **Requirements**: 
  - Hugging Face token
  - Accept model conditions at: https://huggingface.co/pyannote/speaker-diarization-community-1

## Output Formats

### With Speaker Labels
```
SPEAKER_00: "text from speaker 00"
SPEAKER_01: "text from speaker 01"
```

### Plain Text
```
text from speaker 00
text from speaker 01
```

### With Timestamps (Optional)
Set `include_timestamps=True` in export function:
```
[00:00:05.230] SPEAKER_00: "text from speaker 00"
[00:00:12.450] SPEAKER_01: "text from speaker 01"
```

## Quick Reference Card

```
┌─────────────────────────────────────────────────────┐
│ Essential Settings                                  │
├─────────────────────────────────────────────────────┤
│ LANGUAGE         = "nl"          ⭐ Your language  │
│ EXPORT_METHOD    = "robust"      ⭐ Start here     │
│ QUALITY_MODE     = "balanced"    ⭐ Start here     │
│ USE_SILERO_VAD   = True          ⭐ For interviews │
│ NUM_SPEAKERS     = 2             ⭐ If known       │
│ COMPUTE_TYPE     = "float16"     Change if OOM    │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│ Tuning Parameters                                   │
├─────────────────────────────────────────────────────┤
│ VAD_CHUNK_SIZE              5-10 for interviews    │
│ MIN_DIARIZATION_SEGMENT     0.7-1.5 typical        │
│ MIN_SEGMENT_DURATION        0.3-0.5 typical        │
│ USE_CONSERVATIVE_ASSIGNMENT True for rapid speech  │
│ NUM_SPEAKERS = None         Use with MIN/MAX       │
└─────────────────────────────────────────────────────┘
```

## Performance Tips

1. **GPU**: Use `DEVICE = "cuda"` if available (~10x faster)
2. **Exact Count**: Set `NUM_SPEAKERS` exactly (+15% accuracy)
3. **Silero VAD**: Essential for multi-speaker (+550% segmentation)
4. **Test First**: Run `--test --evaluate` before batch processing
5. **Defaults Work**: The default config achieves 85%+ accuracy

---

**Last Updated**: January 2025
**Default Config Achieves**: 85%+ speaker accuracy, 60%+ text similarity