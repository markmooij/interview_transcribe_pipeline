# Usage Examples

Quick reference for common use cases and commands.

## Basic Commands

```bash
# Development: Test with evaluation (recommended first step)
python main.py --test --evaluate

# Production: Process all files
python main.py

# Single file: Process specific file
python main.py --file audio/interview.mp4

# With evaluation: Test with custom gold standard
python main.py --file audio/interview.mp4 --gold audio/gold.txt
```

## Common Workflows

### 1. Development Workflow

```bash
# 1. Test current configuration
python main.py --test --evaluate

# 2. Review metrics
# Look for: Speaker Accuracy >80%, Text Similarity >75%, Combined Score >80%

# 3. If needed, adjust configuration in main.py
vim main.py

# 4. Re-test
python main.py --test --evaluate

# 5. Deploy when satisfied
python main.py
```

### 2. Creating Gold Standards

```bash
# 1. Process file normally
python main.py --file audio/interview_001.mp4

# 2. Review output
cat audio/interview_001_transcription.txt

# 3. Manually correct errors
# - Fix speaker labels (listen to audio)
# - Correct transcription mistakes
# - Save as audio/interview_001_gold.txt

# 4. Test future configurations
python main.py --file audio/interview_001.mp4 --gold audio/interview_001_gold.txt
```

### 3. Testing Export Methods

```bash
# Test all methods and compare
for method in robust sentence segment word; do
    sed -i "s/EXPORT_METHOD = .*/EXPORT_METHOD = \"$method\"/" main.py
    python main.py --test --evaluate | grep "COMBINED SCORE"
done

# Expected output:
# robust:   85-95%  (recommended)
# sentence: 75-85%
# segment:  80-90%
# word:     70-80%
```

### 4. Tuning for Better Accuracy

```bash
# 1. Check baseline
python main.py --test --evaluate

# 2. If speaker accuracy < 80%, set exact count
# Edit main.py: NUM_SPEAKERS = 2
python main.py --test --evaluate

# 3. If still low, try max accuracy mode
# Edit main.py: QUALITY_MODE = "max_accuracy"
python main.py --test --evaluate

# 4. If still low, try different export method
# Edit main.py: EXPORT_METHOD = "segment"
python main.py --test --evaluate
```

## Configuration Examples

### Interview with 2 Speakers (Default)

```python
# In main.py:
LANGUAGE = "nl"                       # or your language
EXPORT_METHOD = "robust"
QUALITY_MODE = "balanced"
USE_SILERO_VAD = True
NUM_SPEAKERS = 2                      # Exact count
MIN_SEGMENT_DURATION = 0.3
```

Run: `python main.py`

Expected: 85%+ speaker accuracy, 15-25 turns

### Rapid Speaker Exchanges

```python
# In main.py:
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

Expected: 90%+ speaker accuracy, 25-35 turns

### Single Speaker / Lecture

```python
# In main.py:
LANGUAGE = "en"
EXPORT_METHOD = "robust"
QUALITY_MODE = "max_quality"
USE_SILERO_VAD = False
PYANNOTE_VAD_ONSET = 0.5
PYANNOTE_VAD_OFFSET = 0.25
NUM_SPEAKERS = 1                      # Exact count
```

Expected: Excellent text quality, 8-15 segments

### Low Memory System

```python
# In main.py:
COMPUTE_TYPE = "int8"
INITIAL_BATCH_SIZE = 8
QUALITY_MODE = "max_quality"
NUM_SPEAKERS = 2                      # Use exact count
MIN_SEGMENT_DURATION = 0.5
```

Memory: ~6GB instead of ~10GB

### Unknown Speaker Count

```python
# In main.py:
LANGUAGE = "en"
EXPORT_METHOD = "robust"
QUALITY_MODE = "balanced"
USE_SILERO_VAD = True
NUM_SPEAKERS = None                   # Use min/max instead
MIN_SPEAKERS = 2
MAX_SPEAKERS = 4
```

Expected: Variable results, less accurate than exact count

## Troubleshooting Scenarios

### Problem: Too Many Segments (Fragmented)

**Symptoms:**
```
Turn Count (output):  35
Turn Count (gold):    16
Turn Count Ratio:     2.19
```

**Solution:**
```python
VAD_CHUNK_SIZE = 15                    # Increase
MIN_DIARIZATION_SEGMENT = 1.5          # Increase
```

Test: `python main.py --test --evaluate`

### Problem: Too Few Segments (Merged)

**Symptoms:**
```
Turn Count (output):  8
Turn Count (gold):    16
Turn Count Ratio:     0.50
```

**Solution:**
```python
VAD_CHUNK_SIZE = 5                     # Decrease
MIN_DIARIZATION_SEGMENT = 0.5          # Decrease
USE_SILERO_VAD = True
```

### Problem: Low Speaker Accuracy

**Symptoms:**
```
Speaker Accuracy:     45.2%
```

**Solution 1 - Set Exact Count:**
```python
NUM_SPEAKERS = 2                       # Your actual count (not None)
```

**Solution 2 - Use Min/Max if Unknown:**
```python
NUM_SPEAKERS = None                    # Set to None
MIN_SPEAKERS = 2
MAX_SPEAKERS = 3                       # Narrow range
```

**Solution 3 - Try Different Method:**
```python
EXPORT_METHOD = "segment"              # Instead of robust
USE_CONSERVATIVE_ASSIGNMENT = True
MIN_SEGMENT_DURATION = 0.5
```

**Solution 4 - Check for Label Swap:**
Listen to first 2-3 turns. If SPEAKER_00 and SPEAKER_01 are reversed, labels are swapped.

### Problem: Out of Memory

**Symptoms:**
```
RuntimeError: CUDA out of memory
```

**Solution:**
```python
COMPUTE_TYPE = "int8"                  # Lower precision
INITIAL_BATCH_SIZE = 4                 # Smaller batches
QUALITY_MODE = "max_quality"           # Fewer segments
```

Restart and run: `python main.py --test`

## Environment Setup

### Set Hugging Face Token

```bash
# Option 1: Environment variable (recommended)
export HF_TOKEN="your_token_here"
python main.py --test

# Option 2: Add to ~/.bashrc
echo 'export HF_TOKEN="your_token_here"' >> ~/.bashrc
source ~/.bashrc
```

### Using Virtual Environment

```bash
# Activate environment
source .venv/bin/activate

# Run pipeline
python main.py --test --evaluate

# Deactivate when done
deactivate
```

## Output Examples

### Speaker-Labeled Output

```
SPEAKER_00: "Wat voor activiteiten gebruikt u deze zwembad?"
SPEAKER_01: "Nu doe ik Aqua Balance en zwemmen voor reuma."
SPEAKER_00: "En welke leeftijd categorie?"
SPEAKER_01: "70 plus."
```

File: `filename_transcription.txt`

### Plain Text Output

```
Wat voor activiteiten gebruikt u deze zwembad?
Nu doe ik Aqua Balance en zwemmen voor reuma.
En welke leeftijd categorie?
70 plus.
```

File: `filename_plain.txt`

## Batch Processing

### Process All Files in Directory

```bash
# Set directory in main.py:
# AUDIO_DIR = "/path/to/audio/files"

python main.py
```

Processes all `.mp4` files recursively.

### Process Specific Files

```bash
# Process multiple specific files
for file in audio/interview_*.mp4; do
    python main.py --file "$file"
done
```

## Performance Optimization

### Fast Processing (Lower Quality)

```python
COMPUTE_TYPE = "float16"               # Fast
QUALITY_MODE = "max_quality"           # Fewer segments
INITIAL_BATCH_SIZE = 32                # Larger batches
```

Speed: ~1-2x real-time on GPU

### High Accuracy (Slower)

```python
COMPUTE_TYPE = "float16"
QUALITY_MODE = "max_accuracy"          # More segments
VAD_CHUNK_SIZE = 3                     # Fine-grained
MIN_DIARIZATION_SEGMENT = 0.5
```

Speed: ~0.5-1x real-time on GPU

## Quick Reference Card

```
┌─────────────────────────────────────────────────────────────┐
│ Most Common Commands                                        │
├─────────────────────────────────────────────────────────────┤
│ python main.py --test --evaluate     Test configuration    │
│ python main.py                        Process all files    │
│ python main.py --file FILE            Process single file  │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ Configuration Quick Fixes                                   │
├─────────────────────────────────────────────────────────────┤
│ Too many turns    → VAD_CHUNK_SIZE = 15                    │
│ Too few turns     → VAD_CHUNK_SIZE = 5                     │
│ Poor speakers     → NUM_SPEAKERS = 2 (not None)            │
│ Unknown count     → NUM_SPEAKERS = None, MIN/MAX = 2/3     │
│ Out of memory     → COMPUTE_TYPE = "int8"                  │
│ Poor text         → QUALITY_MODE = "max_quality"           │
│ Wrong language    → LANGUAGE = "en" (your language)        │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ Target Metrics                                              │
├─────────────────────────────────────────────────────────────┤
│ Speaker Accuracy  > 80%   (90%+ excellent)                 │
│ Text Similarity   > 75%   (85%+ excellent)                 │
│ Turn Count Ratio  0.8-1.2 (0.9-1.1 excellent)             │
│ Combined Score    > 80%   (88%+ excellent)                 │
└─────────────────────────────────────────────────────────────┘
```

## Pro Tips

1. **Always test first**: Run `--test --evaluate` before batch processing
2. **Set exact speaker count**: `NUM_SPEAKERS = 2` (not None) for best accuracy
3. **Use min/max if unknown**: Set `NUM_SPEAKERS = None` and use `MIN_SPEAKERS`/`MAX_SPEAKERS`
4. **Set correct language**: `LANGUAGE = "nl"` or your target language
5. **Use Silero VAD**: Essential for multi-speaker interviews
6. **Start with defaults**: They achieve 85%+ accuracy
7. **One change at a time**: Test after each configuration change
8. **Save gold standards**: Keep corrected outputs for regression testing
9. **Check first 3 turns**: If metrics seem wrong, manually verify labels
10. **Lower VAD_CHUNK_SIZE**: For more segments (interviews)
11. **Higher VAD_CHUNK_SIZE**: For fewer segments (lectures)
12. **Monitor memory**: Use `nvidia-smi` to check GPU usage

## Common Mistakes to Avoid

❌ **Don't**: Change multiple parameters at once
✅ **Do**: Change one parameter, test, then change another

❌ **Don't**: Use wide speaker ranges (MIN_SPEAKERS=1, MAX_SPEAKERS=5) without good reason
✅ **Do**: Set exact count if known (NUM_SPEAKERS=2) or narrow range (2-3)

❌ **Don't**: Set NUM_SPEAKERS to a number AND specify MIN_SPEAKERS/MAX_SPEAKERS
✅ **Do**: Either use NUM_SPEAKERS (exact) OR set NUM_SPEAKERS=None and use MIN/MAX

❌ **Don't**: Forget to set the LANGUAGE parameter
✅ **Do**: Set LANGUAGE to match your audio (e.g., "en", "nl", "de", "fr")

❌ **Don't**: Batch process without testing first
✅ **Do**: Run `--test --evaluate` to verify configuration

❌ **Don't**: Ignore low speaker accuracy (<60%)
✅ **Do**: Investigate and fix (likely wrong speaker count or label swap)

❌ **Don't**: Use Pyannote VAD for multi-speaker interviews
✅ **Do**: Use Silero VAD with small chunk_size (5-10)

## Summary

| Use Case | Command | Key Settings |
|----------|---------|--------------|
| Development | `python main.py --test --evaluate` | Default config |
| Production | `python main.py` | Tested config |
| Single file | `python main.py --file FILE` | As needed |
| Testing config | `python main.py --test --evaluate` | Change one param |
| Low memory | `python main.py` | COMPUTE_TYPE="int8" |
| High accuracy | `python main.py` | NUM_SPEAKERS=exact |

---

**Last Updated**: January 2025
**Default Config**: 85%+ speaker accuracy, 60%+ text similarity