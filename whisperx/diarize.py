from typing import Optional, Union

import numpy as np
import pandas as pd
import torch
from pyannote.audio import Pipeline

from whisperx.audio import SAMPLE_RATE, load_audio
from whisperx.log_utils import get_logger
from whisperx.schema import AlignedTranscriptionResult, TranscriptionResult

logger = get_logger(__name__)


class DiarizationPipeline:
    def __init__(
        self,
        model_name=None,
        use_auth_token=None,
        device: Optional[Union[str, torch.device]] = "cpu",
    ):
        """
        Initialize speaker diarization pipeline.

        Args:
            model_name: Model identifier. Options:
                - "pyannote/speaker-diarization-3.1" (stable, compatible with pyannote.audio 3.x)
                - "pyannote/speaker-diarization-community-1" (requires pyannote.audio 4.0+)
                - "pyannote/speaker-diarization-precision-2" (premium, requires pyannoteAI API key)
            use_auth_token: Authentication token (for backward compatibility)
                - Hugging Face token for community-1 and 3.1
                - pyannoteAI API key for precision-2
                - In pyannote.audio 4.0+, this is passed as 'token' parameter
            device: Device to run model on ("cpu", "cuda", or torch.device)
        """
        if isinstance(device, str):
            device = torch.device(device)
        # Default to community-1 for best accuracy with pyannote.audio 4.0+
        model_config = model_name or "pyannote/speaker-diarization-community-1"
        logger.info(f"Loading diarization model: {model_config}")

        # Monkey-patch torch.load to use weights_only=False for loading this trusted model
        # PyTorch 2.6+ changed the default to weights_only=True, but the model checkpoint
        # contains objects that require full pickle support
        original_torch_load = torch.load

        def _load_with_weights_only_false(*args, **kwargs):
            kwargs["weights_only"] = False
            return original_torch_load(*args, **kwargs)

        torch.load = _load_with_weights_only_false
        try:
            # pyannote.audio 4.0+ uses 'token' instead of 'use_auth_token'
            self.model = Pipeline.from_pretrained(
                model_config, token=use_auth_token
            ).to(device)
        finally:
            # Restore original torch.load
            torch.load = original_torch_load

    def __call__(
        self,
        audio: Union[str, np.ndarray],
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        return_embeddings: bool = False,
    ) -> Union[tuple[pd.DataFrame, Optional[dict[str, list[float]]]], pd.DataFrame]:
        """
        Perform speaker diarization on audio.

        Args:
            audio: Path to audio file or audio array
            num_speakers: Exact number of speakers (if known)
            min_speakers: Minimum number of speakers to detect
            max_speakers: Maximum number of speakers to detect
            return_embeddings: Whether to return speaker embeddings

        Returns:
            If return_embeddings is True:
                Tuple of (diarization dataframe, speaker embeddings dictionary)
            Otherwise:
                Just the diarization dataframe
        """
        if isinstance(audio, str):
            audio = load_audio(audio)
        audio_data = {
            "waveform": torch.from_numpy(audio[None, :]),
            "sample_rate": SAMPLE_RATE,
        }

        # In pyannote.audio 4.0+, return_embeddings parameter doesn't return a tuple
        # Instead, embeddings are included in the DiarizeOutput object
        diarization = self.model(
            audio_data,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        embeddings = None

        # pyannote.audio 4.0+ returns DiarizeOutput object instead of Annotation
        # Extract the speaker_diarization Annotation from DiarizeOutput
        if hasattr(diarization, "speaker_diarization"):
            # pyannote.audio 4.0+ with DiarizeOutput
            annotation = diarization.speaker_diarization
            if (
                return_embeddings
                and hasattr(diarization, "speaker_embeddings")
                and diarization.speaker_embeddings is not None
            ):
                embeddings = diarization.speaker_embeddings
        else:
            # pyannote.audio 3.x with Annotation directly
            annotation = diarization

        diarize_df = pd.DataFrame(
            annotation.itertracks(yield_label=True),
            columns=["segment", "label", "speaker"],
        )
        diarize_df["start"] = diarize_df["segment"].apply(lambda x: x.start)
        diarize_df["end"] = diarize_df["segment"].apply(lambda x: x.end)

        if return_embeddings and embeddings is not None:
            # Handle both numpy array (4.0+) and dict (3.x) formats
            if isinstance(embeddings, np.ndarray):
                speaker_embeddings = {
                    speaker: embeddings[s].tolist()
                    for s, speaker in enumerate(annotation.labels())
                }
            else:
                speaker_embeddings = {
                    speaker: embeddings[s].tolist()
                    for s, speaker in enumerate(annotation.labels())
                }
            return diarize_df, speaker_embeddings

        # For backwards compatibility
        if return_embeddings:
            return diarize_df, None
        else:
            return diarize_df


def assign_word_speakers(
    diarize_df: pd.DataFrame,
    transcript_result: Union[AlignedTranscriptionResult, TranscriptionResult],
    speaker_embeddings: Optional[dict[str, list[float]]] = None,
    fill_nearest: bool = False,
) -> Union[AlignedTranscriptionResult, TranscriptionResult]:
    """
    Assign speakers to words and segments in the transcript.

    Args:
        diarize_df: Diarization dataframe from DiarizationPipeline
        transcript_result: Transcription result to augment with speaker labels
        speaker_embeddings: Optional dictionary mapping speaker IDs to embedding vectors
        fill_nearest: If True, assign speakers even when there's no direct time overlap

    Returns:
        Updated transcript_result with speaker assignments and optionally embeddings
    """
    transcript_segments = transcript_result["segments"]
    for seg in transcript_segments:
        # assign speaker to segment (if any)
        diarize_df["intersection"] = np.minimum(
            diarize_df["end"], seg["end"]
        ) - np.maximum(diarize_df["start"], seg["start"])
        diarize_df["union"] = np.maximum(diarize_df["end"], seg["end"]) - np.minimum(
            diarize_df["start"], seg["start"]
        )
        # remove no hit, otherwise we look for closest (even negative intersection...)
        if not fill_nearest:
            dia_tmp = diarize_df[diarize_df["intersection"] > 0]
        else:
            dia_tmp = diarize_df
        if len(dia_tmp) > 0:
            # sum over speakers
            speaker = (
                dia_tmp.groupby("speaker")["intersection"]
                .sum()
                .sort_values(ascending=False)
                .index[0]
            )
            seg["speaker"] = speaker

        # assign speaker to words
        if "words" in seg:
            for word in seg["words"]:
                if "start" in word:
                    diarize_df["intersection"] = np.minimum(
                        diarize_df["end"], word["end"]
                    ) - np.maximum(diarize_df["start"], word["start"])
                    diarize_df["union"] = np.maximum(
                        diarize_df["end"], word["end"]
                    ) - np.minimum(diarize_df["start"], word["start"])
                    # remove no hit
                    if not fill_nearest:
                        dia_tmp = diarize_df[diarize_df["intersection"] > 0]
                    else:
                        dia_tmp = diarize_df
                    if len(dia_tmp) > 0:
                        # sum over speakers
                        speaker = (
                            dia_tmp.groupby("speaker")["intersection"]
                            .sum()
                            .sort_values(ascending=False)
                            .index[0]
                        )
                        word["speaker"] = speaker

    # Add speaker embeddings to the result if provided
    if speaker_embeddings is not None:
        transcript_result["speaker_embeddings"] = speaker_embeddings

    return transcript_result


class Segment:
    def __init__(self, start: int, end: int, speaker: Optional[str] = None):
        self.start = start
        self.end = end
        self.speaker = speaker
