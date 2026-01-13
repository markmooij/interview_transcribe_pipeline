# Testing and Evaluation Guide

Quick guide for testing the transcription pipeline and evaluating output quality.

## Quick Start

```bash
# Test with evaluation (recommended first step)
python main.py --test --evaluate

# Quick test without evaluation
python main.py --test

# Test specific file
python main.py --file audio/interview.mp4

# Test with custom gold standard
python main.py --file audio/interview.mp4 --gold audio/gold.txt
```

## Command-Line Arguments

| Argument | Description | Example |
|----------|-------------|---------|
| `--test` | Process test file (`test/1.mp4`) | `python main.py --test` |
| `--evaluate` | Evaluate against gold standard | `python main.py --test --evaluate` |
| `--file <path>` | Process specific file | `python main.py --file audio/interview.mp4` |
| `--gold <path>` | Custom gold standard | `python main.py --file audio.mp4 --gold gold.txt` |

## Evaluation Metrics

When using `--evaluate`, you'll see:

```
OVERALL METRICS:
  Speaker Accuracy:     95.2%    ← % correct speaker labels (50% weight)
  Text Similarity:      92.5%    ← Transcription quality (30% weight)
  Turn Count (output):  21
  Turn Count (gold):    21
  Turn Count Ratio:     1.00     ← Segmentation accuracy (20% weight)
  
COMBINED SCORE: 94.1%            ← Overall quality metric
```

### Metric Targets

| Metric | Good | Excellent | Notes |
|--------|------|-----------|-------|
| Speaker Accuracy | >80% | >90% | Most important metric |
| Text Similarity | >75% | >85% | Depends on audio quality |
| Turn Count Ratio | 0.8-1.2 | 0.9-1.1 | Close to 1.0 is ideal |
| Combined Score | >80% | >88% | Weighted average |

### What the Metrics Mean

**Speaker Accuracy:**
- Percentage of turns with correct speaker label
- Based on text similarity matching between output and gold standard
- Automatically handles minor text differences

**Text Similarity:**
- How accurately the speech was transcribed
- Uses normalized, case-insensitive sequence matching
- Ignores punctuation and extra whitespace

**Turn Count Ratio:**
- Output turns / gold standard turns
- >1.0 means fragmentation (too many turns)
- <1.0 means over-merging (too few turns)

## Gold Standard Format

Required format for evaluation:

```
SPEAKER_00: "Text spoken by speaker 00"
SPEAKER_01: "Text spoken by speaker 01"
SPEAKER_00: "More text from speaker 00"
```

**Requirements:**
- Each line: `SPEAKER_XX: "text"`
- Speaker labels: `SPEAKER_00`, `SPEAKER_01`, or `UNKNOWN`
- Text in double quotes
- One turn per line

## Creating Gold Standards

```bash
# 1. Process file
python main.py --file audio/interview.mp4

# 2. Manually review and correct
# - Open audio/interview_transcription.txt
# - Fix speaker labels (compare with audio)
# - Correct any transcription errors
# - Save as audio/interview_gold.txt

# 3. Test future configurations
python main.py --file audio/interview.mp4 --gold audio/interview_gold.txt
```

## Development Workflow

```bash
# 1. Check current performance
python main.py --test --evaluate

# 2. Make configuration changes in main.py
vim main.py  # Edit EXPORT_METHOD, QUALITY_MODE, etc.

# 3. Test changes
python main.py --test --evaluate

# 4. Compare results - if improved, deploy
python main.py  # Process all files
```

## Troubleshooting Low Scores

### Speaker Accuracy < 80%

**Possible causes:**
- Incorrect speaker count
- Over-merging of segments
- Label swap (SPEAKER_00/SPEAKER_01 reversed)

**Solutions:**
```python
# 1. Set exact speaker count
NUM_SPEAKERS = 2  # Your actual count

# 2. Use more precise segmentation
QUALITY_MODE = "max_accuracy"
VAD_CHUNK_SIZE = 5

# 3. Try conservative assignment
USE_CONSERVATIVE_ASSIGNMENT = True

# 4. Try different export method
EXPORT_METHOD = "segment"
```

**Check for label swap:**
If you see high accuracy for one speaker but low for the other, labels may be swapped. Manually verify first few turns against audio.

### Text Similarity < 75%

**Possible causes:**
- Poor audio quality
- Wrong language setting
- Word alignment errors
- Background noise

**Solutions:**
```python
# 1. Use quality mode
QUALITY_MODE = "max_quality"

# 2. Ensure correct language
# In main.py, check whisper_model.transcribe() has correct language="nl"

# 3. Use robust export
EXPORT_METHOD = "robust"
```

**Check audio:**
- Play file in audio player
- Listen for clarity, background noise
- Verify file format is supported

### Turn Count Ratio Off (< 0.8 or > 1.2)

**Too many turns (>1.2):**
```python
VAD_CHUNK_SIZE = 15              # Increase (more merging)
MIN_DIARIZATION_SEGMENT = 1.5    # Filter more segments
```

**Too few turns (<0.8):**
```python
VAD_CHUNK_SIZE = 5               # Decrease (less merging)
MIN_DIARIZATION_SEGMENT = 0.7    # Keep more segments
USE_SILERO_VAD = True            # Better segmentation
```

## Testing Different Configurations

### Method 1: Manual Testing

```bash
# Test robust method
vim main.py  # Set EXPORT_METHOD = "robust"
python main.py --test --evaluate > results_robust.txt

# Test sentence method
vim main.py  # Set EXPORT_METHOD = "sentence"
python main.py --test --evaluate > results_sentence.txt

# Compare
grep "COMBINED SCORE" results_*.txt
```

### Method 2: Automated Testing

```bash
#!/bin/bash
# test_configs.sh

for method in robust sentence segment word; do
    sed -i "s/EXPORT_METHOD = .*/EXPORT_METHOD = \"$method\"/" main.py
    python main.py --test --evaluate | grep "COMBINED SCORE"
done
```

## Test Configuration

Edit `main.py` (lines 72-73) to change test files:

```python
TEST_FILE = "test/multiple-speakers-16k.wav"
GOLD_STANDARD_FILE = "test/1.mp4_transcription_gold.txt"
```

**Default test file:** `test/multiple-speakers-16k.wav` - A WAV file with multiple speakers suitable for testing the pipeline without requiring the full video file.

## Example Output

```
================================================================================
Processing file: 1.mp4
================================================================================

[1/4] Loading audio...
✓ Audio loaded

[2/4] Transcribing...
✓ Transcription successful with batch_size=16
Detected language: nl
Number of segments: 26

[3/4] Aligning transcription...
✓ Alignment complete
  Words aligned: 142/142 (100.0%)

[4/4] Performing speaker diarization...
✓ Speaker assignment complete
  Words with speaker labels: 142/142 (100.0%)

[Export] Saving transcription...
✓ Transcription exported (robust method) to: test/1.mp4_transcription.txt
  Total speaker turns: 19

✓ Successfully processed 1.mp4

================================================================================
EVALUATING AGAINST GOLD STANDARD
================================================================================

OVERALL METRICS:
  Speaker Accuracy:     85.7%
  Text Similarity:      61.8%
  Turn Count (output):  19
  Turn Count (gold):    16
  Turn Count Ratio:     1.19
  Aligned Turns:        14

DETAILED TURN-BY-TURN COMPARISON:
--------------------------------------------------------------------------------

[1] ✓ Text Similarity: 98.5%
  OUTPUT: SPEAKER_00: "Wat voor activiteiten gebruikt u deze zwembad..."
  GOLD:   SPEAKER_00: "Wat voor activiteiten gebruikt u deze zwembad..."

[2] ✓ Text Similarity: 96.3%
  OUTPUT: SPEAKER_01: "Nu doe ik Aqua Balance en zwemmen voor reuma..."
  GOLD:   SPEAKER_01: "Nu doe ik Aqua Balance en zwemmen voor reuma..."

... and 17 more turns

================================================================================

COMBINED SCORE: 79.5%
  (50% speaker accuracy + 30% text similarity + 20% turn count)
```

## Key Insights from Testing

### Silero VAD is Critical
- Default Pyannote VAD: 4 segments (25s average) → Poor speaker separation
- Silero VAD (chunk_size=5): 26 segments (4s average) → Good speaker separation
- **Impact**: +550% segmentation improvement

### Word Alignment Errors are Common
- Single words can span 5+ seconds due to alignment errors
- Solution: Use `EXPORT_METHOD = "robust"` to bypass word-level timing
- **Impact**: Reduces fragmentation, improves text quality

### Exact Speaker Count Matters
- Using `NUM_SPEAKERS = 2` vs `MIN_SPEAKERS = 2, MAX_SPEAKERS = 3`
- Exact count prevents false detections from noise
- **Impact**: +15% accuracy improvement

### Label Normalization May Swap Labels
- Pipeline normalizes SPEAKER_00 as first speaker chronologically
- Gold standard may use different convention
- Solution: Manually verify first few turns if accuracy is exactly inverted

## Advanced: CI/CD Integration

```bash
#!/bin/bash
# ci_test.sh

python main.py --test --evaluate > test_output.txt

SCORE=$(grep "COMBINED SCORE:" test_output.txt | grep -oP '\d+\.\d+')

if (( $(echo "$SCORE > 80.0" | bc -l) )); then
    echo "✓ Test passed: $SCORE%"
    exit 0
else
    echo "✗ Test failed: $SCORE%"
    exit 1
fi
```

## Tips for Better Testing

1. **Use Representative Audio** - Test with audio similar to production use
2. **Multiple Test Files** - Create gold standards for different scenarios
3. **Track Over Time** - Keep logs of scores after configuration changes
4. **Test Before Deploy** - Always run `--test --evaluate` before batch processing
5. **Verify First Few Turns** - Manually check if metrics seem wrong

## File Locations

### Input Files
- **Test audio**: `test/multiple-speakers-16k.wav`
- **Gold standard**: `test/1.mp4_transcription_gold.txt`
- **Output**: `test/multiple-speakers-16k_transcription.txt`
- **Plain text**: `test/multiple-speakers-16k_plain.txt`

**Note:** The test file is a WAV audio file for easy distribution. The MP4 file (`test/1.mp4`) is available for reference but not required for testing.

## Configuration Parameters

Key parameters to adjust during testing:

```python
# In main.py:
LANGUAGE = "nl"                       # Change to your language
NUM_SPEAKERS = 2                      # Set exact count or None
MIN_SPEAKERS = 2                      # Used when NUM_SPEAKERS is None
MAX_SPEAKERS = 3                      # Used when NUM_SPEAKERS is None
MIN_SEGMENT_DURATION = 0.3            # Minimum segment duration
PYANNOTE_VAD_ONSET = 0.5              # Pyannote VAD threshold
PYANNOTE_VAD_OFFSET = 0.25            # Pyannote VAD offset
```

## Quick Reference

| Command | Use Case |
|---------|----------|
| `python main.py --test --evaluate` | Development testing (recommended) |
| `python main.py --test` | Quick functionality check |
| `python main.py --file FILE --gold GOLD` | Test specific file with evaluation |
| `python main.py --file FILE` | Process without evaluation |
| `python main.py` | Batch production run |

**For most development work, use:** `python main.py --test --evaluate`

---

**Last Updated**: January 2025