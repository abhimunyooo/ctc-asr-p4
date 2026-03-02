# ============================================================
# dataset.py
# ============================================================
# What does this file do?
#   PyTorch needs data in a specific format.
#   This file:
#     1. Loads LibriSpeech audio + transcripts
#     2. Converts audio -> Log-Mel features
#     3. Converts text -> token indices
#     4. Pads batches so all samples have the same length
#        (required because sentences have different lengths)
#
# Key concept: PADDING
#   Audio frames:   [T1, 80], [T2, 80], [T3, 80]  <- different T
#   After padding:  [Tmax, 80] for all — padded with zeros
#   We also record the REAL lengths so CTC knows what's real
# ============================================================

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torchaudio

# Import our own modules
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from feature_extractor import extract_features
from tokenizer import encode


class LibriSpeechDataset(Dataset):
    """
    Wraps torchaudio's LibriSpeech dataset.
    Each item returns:
        features  : Log-Mel tensor [T, n_mels]
        targets   : Token indices  [L]  (L = transcript length)
    """

    def __init__(self, root, url="train-clean-100", download=True, max_samples=None):
        """
        root        : folder to store/load the dataset
        url         : which LibriSpeech split to use
        max_samples : use only first N samples (for quick experiments)
        """
        self.dataset = torchaudio.datasets.LIBRISPEECH(
            root=root, url=url, download=download
        )
        # Limit dataset size for fast training
        self.max_samples = max_samples or len(self.dataset)

    def __len__(self):
        return min(self.max_samples, len(self.dataset))

    def __getitem__(self, idx):
        # LibriSpeech returns: waveform, sample_rate, transcript, ...
        waveform, sample_rate, transcript, *_ = self.dataset[idx]

        # Convert audio -> features
        features = extract_features(waveform, sample_rate)  # [T, 80]

        # Convert transcript -> indices
        targets = torch.tensor(encode(transcript), dtype=torch.long)

        return features, targets


def collate_fn(batch):
    """
    Called by DataLoader to merge a list of samples into a batch.

    Why do we need this?
      Each sample has a DIFFERENT length (different audio duration).
      PyTorch tensors in a batch must all be the same size.
      Solution: PAD shorter sequences with zeros.

    Returns:
        features_padded  : [B, T_max, n_mels]  — padded audio features
        targets_padded   : [B, L_max]           — padded token sequences
        feature_lengths  : [B]                  — real lengths (before padding)
        target_lengths   : [B]                  — real transcript lengths
    """
    features_list = [item[0] for item in batch]   # list of [T_i, 80]
    targets_list  = [item[1] for item in batch]   # list of [L_i]

    # Record the REAL lengths before padding
    feature_lengths = torch.tensor([f.shape[0] for f in features_list])
    target_lengths  = torch.tensor([t.shape[0] for t in targets_list])

    # Pad features: pad_sequence pads to the longest in the batch
    # batch_first=True gives shape [B, T_max, 80]
    features_padded = pad_sequence(features_list, batch_first=True, padding_value=0.0)

    # Pad targets similarly: [B, L_max]
    targets_padded = pad_sequence(targets_list, batch_first=True, padding_value=0)

    return features_padded, targets_padded, feature_lengths, target_lengths


def get_dataloader(root, url="train-clean-100", batch_size=8,
                   max_samples=None, download=True, shuffle=True):
    """
    Convenience function: returns a ready-to-use DataLoader.
    """
    dataset = LibriSpeechDataset(root, url, download, max_samples)
    loader  = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        collate_fn  = collate_fn,   # our custom padding function
        num_workers = 0,            # 0 = load in main process (simpler)
    )
    print(f"Dataset: {len(dataset)} samples | Batch size: {batch_size} | Batches: {len(loader)}")
    return loader


# ============================================================
# Quick test (won't actually download, just shows structure)
# ============================================================
if __name__ == "__main__":
    print("Dataset module loaded successfully.")
    print("To test: call get_dataloader(root='./data') with internet access.")