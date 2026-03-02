# ============================================================
# feature_extractor.py
# ============================================================
# What is a Log-Mel Spectrogram?
#   Raw audio is just a wave — thousands of numbers per second.
#   We can't feed that directly into a model efficiently.
#
#   Instead we convert it to a "picture of sound":
#     1. Split audio into small overlapping frames (e.g. 25ms)
#     2. Apply FFT to get frequency content per frame
#     3. Map frequencies to Mel scale (matches human hearing)
#     4. Take log (compresses the range, helps training)
#
#   Output shape: [T, n_mels]
#     T       = number of time frames
#     n_mels  = number of mel frequency bands (e.g. 80)
# ============================================================

import torch
import torchaudio


# --- Default settings ---
SAMPLE_RATE   = 16000   # LibriSpeech is 16kHz
N_MELS        = 80      # Number of mel frequency bins
N_FFT         = 400     # FFT window size  (~25ms at 16kHz)
HOP_LENGTH    = 160     # Hop between frames (~10ms at 16kHz)
WIN_LENGTH    = 400     # Window length for each frame


# Build the mel transform once (reuse it for efficiency)
# torchaudio.transforms.MelSpectrogram does steps 1-3 above
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate = SAMPLE_RATE,
    n_fft       = N_FFT,
    hop_length  = HOP_LENGTH,
    win_length  = WIN_LENGTH,
    n_mels      = N_MELS,
)


def extract_features(waveform, sample_rate):
    """
    Convert raw audio waveform into a Log-Mel spectrogram.

    Args:
        waveform    : torch.Tensor of shape [channels, time]
        sample_rate : int, sample rate of the audio

    Returns:
        log_mel     : torch.Tensor of shape [T, n_mels]
                      (time-first, ready for LSTM input)
    """
    # Step 1: Resample if needed (LibriSpeech is already 16kHz)
    if sample_rate != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(
            orig_freq = sample_rate,
            new_freq  = SAMPLE_RATE
        )
        waveform = resampler(waveform)

    # Step 2: If stereo, average to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Step 3: Compute Mel Spectrogram
    # Shape: [1, n_mels, T]
    mel_spec = mel_transform(waveform)

    # Step 4: Take log (add small value to avoid log(0))
    # Shape: [1, n_mels, T]
    log_mel = torch.log(mel_spec + 1e-9)

    # Step 5: Squeeze channel dim and transpose to [T, n_mels]
    # Models expect time as first dimension
    log_mel = log_mel.squeeze(0).transpose(0, 1)

    return log_mel


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    # Simulate 1 second of random audio at 16kHz
    fake_audio  = torch.randn(1, SAMPLE_RATE)
    features    = extract_features(fake_audio, SAMPLE_RATE)

    print(f"Input  shape: {fake_audio.shape}   (channels, samples)")
    print(f"Output shape: {features.shape}  (time_frames, mel_bins)")
    print(f"\nInterpretation: {features.shape[0]} frames, each with {features.shape[1]} mel features")