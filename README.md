# Interview Transcription Pipeline

Production-ready audio transcription with speaker diarization using WhisperX and pyannote.audio.

## Features

- 🎙️ **High-Quality Transcription** - Whisper large-v3 model
- 👥 **Speaker Diarization** - Identifies and labels different speakers (85%+ accuracy)
- 🚀 **Automatic Batch Processing** - Process multiple files recursively
- 🧪 **Test Mode** - Quick validation with single file
- 📊 **Quality Evaluation** - Compare against gold standards
- ⚙️ **Configurable** - Multiple export methods and quality modes
- 🔄 **Auto-Recovery** - Handles OOM errors with batch size reduction
- 📝 **Multiple Outputs** - Speaker-labeled and plain text versions

## Quick Start

### Installation

**Quick Setup with uv (recommended):**

```bash
# 1. Install uv (fast Python package installer)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -r requirements.txt

# 3. Set up Hugging Face token
echo "HF_TOKEN=your_token_here" > .env

# Get token from: https://huggingface.co/settings/tokens
# Accept model conditions at: https://huggingface.co/pyannote/speaker-diarization-community-1
```

**Traditional pip setup:**
```bash
pip install -r requirements.txt
export HF_TOKEN="your_huggingface_token"
```

See [SETUP.md](SETUP.md) for complete installation instructions.

### Basic Usage

```bash
# Test with evaluation (recommended first step)
python main.py --test --evaluate

# Process all files
python main.py

# Process specific file
python main.py --file path/to/audio.mp4
```

## Configuration

Edit `main.py` (lines 27-78) for all settings:

```python
# Core Settings
LANGUAGE = "nl"                       # Language code (en, nl, de, fr, etc.)
EXPORT_METHOD = "robust"              # Handles word alignment errors
QUALITY_MODE = "balanced"             # Good balance of quality/accuracy
USE_SILERO_VAD = True                 # Better for multi-speaker interviews

# Speaker Configuration
NUM_SPEAKERS = None                   # Set to exact number (e.g., 2) or None
MIN_SPEAKERS = 2                      # Used when NUM_SPEAKERS is None
MAX_SPEAKERS = 3                      # Used when NUM_SPEAKERS is None

# VAD Parameters (Pyannote only)
PYANNOTE_VAD_ONSET = 0.5              # Speech detection threshold
PYANNOTE_VAD_OFFSET = 0.25            # End of speech threshold

# Advanced Settings
COMPUTE_TYPE = "float16"              # Use "int8" for lower memory
MIN_SEGMENT_DURATION = 0.3            # Minimum segment duration (seconds)
USE_CONSERVATIVE_ASSIGNMENT = True    # True for rapid exchanges
```

### Export Methods

| Method | Best For | Description |
|--------|----------|-------------|
| `robust` ⭐ | General use | Handles word alignment errors, smart merging |
| `sentence` | Clean audio | Uses word timings to split sentences |
| `segment` | Rapid exchanges | Groups words by diarization timing |
| `word` | Simple cases | Built-in WhisperX method |

### Quality Modes

| Mode | VAD Chunk | Min Segment | Best For |
|------|-----------|-------------|----------|
| `balanced` ⭐ | 20s | 1.0s | Recommended starting point |
| `max_quality` | 20s | 1.5s | Better transcription, fewer segments |
| `max_accuracy` | 5s | 0.7s | Better speaker detection, more segments |

## Usage Modes

### 1. Test Mode (Recommended for Development)

```bash
# Quick test
python main.py --test

# Test with evaluation
python main.py --test --evaluate
```

**Output:**
```
OVERALL METRICS:
  Speaker Accuracy:     95.2%
  Text Similarity:      92.5%
  Combined Score:       94.1%
```

### 2. Single File Mode

```bash
# Process specific file
python main.py --file audio/interview.mp4

# Process with evaluation
python main.py --file audio/interview.mp4 --gold audio/gold.txt
```

### 3. Batch Processing (Production)

```bash
# Process all .mp4 files in AUDIO_DIR
python main.py
```

## Output Format

**Speaker-Labeled** (`_transcription.txt`):
```
SPEAKER_00: "Wat voor activiteiten gebruikt u deze zwembad?"
SPEAKER_01: "Nu doe ik Aqua Balance en zwemmen voor reuma."
```

**Plain Text** (`_plain.txt`):
```
Wat voor activiteiten gebruikt u deze zwembad?
Nu doe ik Aqua Balance en zwemmen voor reuma.
```

## Evaluation Metrics

When using `--evaluate`:

- **Speaker Accuracy** (50% weight) - % of turns with correct speaker
- **Text Similarity** (30% weight) - Transcription quality
- **Turn Count Ratio** (20% weight) - Segmentation accuracy
- **Combined Score** - Overall quality metric

**Target Scores:** Speaker Accuracy >90%, Text Similarity >85%, Combined Score >88%

## Key Technical Features

### Silero VAD Integration

The pipeline uses **Silero VAD** with aggressive segmentation (`chunk_size=5-20s`) to prevent Whisper from merging speech into overly long segments. This is critical for multi-speaker interviews.

**Impact:** Improves segmentation from ~4 long segments to 20-30 properly-sized segments, enabling accurate speaker assignment.

### Robust Export Method

Uses **sentence-level timing** instead of problematic word-level timing to bypass word alignment errors. This method:
- Assigns speakers based on segment overlap with diarization
- Implements smart merging to reduce fragmentation
- Filters suspicious alignments (single word spanning >5 seconds)

### Speaker Label Normalization

Automatically normalizes speaker labels so `SPEAKER_00` is always the first speaker chronologically, ensuring consistent labeling across runs.

### Pyannote.audio 4.0+ Compatibility

The pipeline includes compatibility fixes for pyannote.audio 4.0+:
- Updated `use_auth_token` → `token` parameter
- Handles `DiarizeOutput` object structure
- Uses `speaker-diarization-community-1` model (6-12% better accuracy)

## Troubleshooting

### Out of Memory Errors

```python
COMPUTE_TYPE = "int8"           # Instead of "float16"
INITIAL_BATCH_SIZE = 8          # Instead of 16
QUALITY_MODE = "max_quality"    # Fewer segments = less memory
```

### Poor Speaker Accuracy (<80%)

```python
NUM_SPEAKERS = 2                      # Set exact count
USE_CONSERVATIVE_ASSIGNMENT = True    # Better for rapid exchanges
QUALITY_MODE = "max_accuracy"         # More precise segmentation
USE_SILERO_VAD = True                 # Better for interviews
```

### Incorrect Text (<75% similarity)

```python
QUALITY_MODE = "max_quality"    # Better transcription
# Check: Audio quality, language setting ("nl" for Dutch)
```

### Too Many/Few Speaker Turns

**Too many turns (fragmented):**
```python
VAD_CHUNK_SIZE = 20                  # Larger chunks
MIN_DIARIZATION_SEGMENT = 1.5        # Filter more segments
```

**Too few turns (merged):**
```python
VAD_CHUNK_SIZE = 5                   # Smaller chunks
MIN_DIARIZATION_SEGMENT = 0.7        # Keep more segments
```

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- ~10GB GPU memory (float16) or ~6GB (int8)
- Hugging Face account and token

## Models Used

- **Whisper**: `large-v3` (~3GB)
- **Diarization**: `pyannote/speaker-diarization-community-1`
- **Language**: Dutch (`nl`) - configurable in code

## Documentation

- **[SETUP.md](SETUP.md)** - Complete installation guide with uv
- **[TESTING_GUIDE.md](TESTING_GUIDE.md)** - Complete testing and evaluation guide
- **[CONFIG_REFERENCE.md](CONFIG_REFERENCE.md)** - All configuration parameters
- **[USAGE_EXAMPLES.md](USAGE_EXAMPLES.md)** - Quick reference commands

## Development Workflow

```bash
# 1. Make configuration changes
vim main.py

# 2. Test changes
python main.py --test --evaluate

# 3. If scores are good (>88%), deploy
python main.py
```

## Performance Tips

1. **Use GPU** - Set `DEVICE = "cuda"` if available
2. **Set Exact Speaker Count** - `NUM_SPEAKERS = 2` for best accuracy
3. **Use Silero VAD** - Better for multi-speaker content
4. **Test First** - Always run `--test --evaluate` before batch processing
5. **Start with Defaults** - The default configuration achieves 85%+ accuracy

## Project Status

- ✅ **Production Ready** - Achieves 85%+ speaker accuracy
- ✅ **Fully Tested** - Comprehensive evaluation framework
- ✅ **Well Documented** - Complete guides and references
- ✅ **Clean Code** - 1351 lines, well-organized
- ✅ **No External APIs** - Runs 100% locally

## Citation and Third-Party Packages

This project builds on and integrates several open-source libraries. Full credit is given to the original authors and maintainers of these projects.

### Third-Party Dependencies

- **indic-numtowords**  
  A library for converting numeric values to words, with support for Indic languages.  
  Repository: https://github.com/AI4Bharat/indic-numtowords  
  License: See repository for license details.

- **Demucs**  
  Deep learning–based audio source separation, used in this pipeline for audio preprocessing.  
  Repository: https://github.com/MahmoudAshraf97/demucs  
  License: See repository for license details.

- **Deep Multilingual Punctuation**  
  Restores punctuation and sentence structure in transcribed text across multiple languages.  
  Repository: https://github.com/oliverguhr/deepmultilingualpunctuation  
  License: See repository for license details.

- **CTC Forced Aligner**  
  Performs forced alignment between audio and text using CTC-based models.  
  Repository: https://github.com/MahmoudAshraf97/ctc-forced-aligner  
  License: See repository for license details.

Each of these packages is used in accordance with its respective license.  
This repository does not claim ownership of any third-party code and includes references solely for attribution and transparency.


## License

[Your License Here]

## Support

For issues or questions, please [open an issue](link-to-issues).

---

**Version**: 2.0 (Production Ready)  
**Last Updated**: January 2025
