# ============================================================
# model.py
# ============================================================
# What is the model doing?
#
#   Input:  Log-Mel features  [B, T, 80]
#             B = batch size
#             T = number of time frames
#             80 = mel features per frame
#
#   Step 1 — BiLSTM:
#     Reads the sequence forward AND backward.
#     Learns what sounds like what in context.
#     Output: [B, T, hidden*2]  (bidirectional doubles the size)
#
#   Step 2 — Linear layer:
#     Maps each time step to a score for each token in vocab.
#     Output: [B, T, vocab_size]
#
#   Step 3 — Log-Softmax:
#     Turns scores into log-probabilities.
#     CTC loss requires log-probabilities.
#
# Why BiLSTM?
#   Speech recognition benefits from future context.
#   "I went to the bank" — "bank" meaning depends on full sentence.
#   BiLSTM reads both directions to capture this.
# ============================================================

import torch
import torch.nn as nn
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from tokenizer import VOCAB_SIZE


def build_model(
    input_size  = 80,       # mel features per frame
    hidden_size = 256,      # LSTM hidden units per direction
    num_layers  = 2,        # number of stacked LSTM layers
    dropout     = 0.3,      # dropout between LSTM layers (regularization)
):
    """
    Builds and returns the ASR model.

    Architecture:
        BiLSTM (2 layers) -> Linear -> LogSoftmax

    Returns a nn.Sequential-like module.
    We use a simple nn.Module subclass internally,
    but it's created and returned as a plain object.
    """

    # We need a tiny wrapper because nn.Sequential can't handle
    # the LSTM's tuple output (output, (h_n, c_n))
    class CTCModel(nn.Module):
        def __init__(self):
            super().__init__()

            # BiLSTM: reads sequence in both directions
            # batch_first=True means input shape is [B, T, features]
            self.lstm = nn.LSTM(
                input_size   = input_size,
                hidden_size  = hidden_size,
                num_layers   = num_layers,
                batch_first  = True,
                bidirectional= True,       # <-- both directions!
                dropout      = dropout if num_layers > 1 else 0,
            )

            # Linear: maps hidden states to vocab scores
            # hidden_size * 2 because bidirectional doubles the output
            self.linear = nn.Linear(hidden_size * 2, VOCAB_SIZE)

            # Log-Softmax along the vocab dimension
            # CTC loss expects log-probabilities
            self.log_softmax = nn.LogSoftmax(dim=-1)

        def forward(self, x):
            """
            x: [B, T, input_size]  — batch of mel features

            Returns: [B, T, VOCAB_SIZE] — log-probs per frame per token
            """
            # LSTM returns (output, (h_n, c_n))
            # We only need 'output': [B, T, hidden*2]
            lstm_out, _ = self.lstm(x)

            # Linear: [B, T, hidden*2] -> [B, T, VOCAB_SIZE]
            logits = self.linear(lstm_out)

            # Log-softmax: [B, T, VOCAB_SIZE]
            log_probs = self.log_softmax(logits)

            return log_probs

    model = CTCModel()

    # Print a summary
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model built!")
    print(f"  input_size  : {input_size}")
    print(f"  hidden_size : {hidden_size} (x2 for bidirectional = {hidden_size*2})")
    print(f"  num_layers  : {num_layers}")
    print(f"  vocab_size  : {VOCAB_SIZE}")
    print(f"  Total params: {total_params:,}")

    return model


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    model = build_model()

    # Fake batch: 4 samples, 100 time frames, 80 mel features
    fake_input = torch.randn(4, 100, 80)
    output = model(fake_input)

    print(f"\nInput  shape : {fake_input.shape}  [B, T, mel]")
    print(f"Output shape : {output.shape}  [B, T, vocab]")
    print(f"Expected     : [4, 100, {VOCAB_SIZE}]")