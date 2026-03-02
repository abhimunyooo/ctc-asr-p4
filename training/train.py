# ============================================================
# train.py
# ============================================================
# This is where we actually TRAIN the model.
#
# Training loop overview:
#   For each epoch:
#     For each batch of (audio, transcript):
#       1. Forward pass: audio -> model -> log-probs
#       2. Compute CTC loss (how wrong is the model?)
#       3. Backward pass: compute gradients
#       4. Update weights: optimizer takes a step
#
# CTC Loss — how does it work?
#   Given:
#     - Model output: log-probs [T, vocab]  (per frame)
#     - Target:       token sequence [L]    (per character)
#   CTC figures out ALL possible alignments of L chars into T frames
#   and maximizes the probability of the correct ones.
#   This means we don't need to know WHEN each character was spoken!
# ============================================================

import torch
import torch.nn as nn
import sys, os

# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model import build_model
from dataset import get_dataloader
from tokenizer import BLANK_IDX

# ============================================================
# CONFIG — change these to experiment
# ============================================================
DATA_ROOT    = "./data"
TRAIN_SPLIT  = "train-clean-100"
MAX_SAMPLES  = 200          # use only 200 samples for quick training
BATCH_SIZE   = 8
NUM_EPOCHS   = 10
LEARNING_RATE = 1e-3
HIDDEN_SIZE  = 256
NUM_LAYERS   = 2
SAVE_PATH    = "./checkpoints/model.pt"

# ============================================================
# SETUP
# ============================================================

os.makedirs("./checkpoints", exist_ok=True)

# Use GPU if available, otherwise CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Build the model
model = build_model(hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS)
model = model.to(device)

# CTC Loss
# blank=BLANK_IDX tells it which index is the blank token
# reduction='mean' averages the loss over the batch
ctc_loss_fn = nn.CTCLoss(blank=BLANK_IDX, reduction='mean', zero_infinity=True)
# zero_infinity=True: ignore samples that cause infinite loss (bad padding)

# Optimizer — Adam is a good default
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Load data
print(f"\nLoading dataset (first {MAX_SAMPLES} samples)...")
train_loader = get_dataloader(
    root        = DATA_ROOT,
    url         = TRAIN_SPLIT,
    batch_size  = BATCH_SIZE,
    max_samples = MAX_SAMPLES,
    download    = True,
)

# ============================================================
# TRAINING LOOP
# ============================================================

print(f"\nStarting training for {NUM_EPOCHS} epochs...\n")

for epoch in range(1, NUM_EPOCHS + 1):

    model.train()  # put model in training mode (enables dropout)
    total_loss = 0.0
    num_batches = 0

    for batch_idx, (features, targets, feat_lengths, tgt_lengths) in enumerate(train_loader):

        # Move everything to device (GPU or CPU)
        features    = features.to(device)      # [B, T, 80]
        targets     = targets.to(device)       # [B, L]
        feat_lengths = feat_lengths.to(device)
        tgt_lengths  = tgt_lengths.to(device)

        # ---- Forward pass ----
        # model output: [B, T, vocab_size]
        log_probs = model(features)

        # CTC Loss expects:
        #   log_probs : [T, B, vocab_size]  <- TIME first!
        #   targets   : [sum of all target lengths]  <- FLAT!
        log_probs_ctc = log_probs.permute(1, 0, 2)  # [T, B, vocab]

        # Flatten targets into a 1D tensor
        # e.g. [[1,2,3], [4,5]] -> [1, 2, 3, 4, 5]
        targets_flat = targets[:, :tgt_lengths.max()].contiguous().view(-1)
        # Remove padding by using only valid length entries
        # Actually CTCLoss uses tgt_lengths to know where each sample ends
        # Let's properly flatten:
        targets_flat = torch.cat([targets[i, :tgt_lengths[i]] for i in range(targets.shape[0])])

        loss = ctc_loss_fn(log_probs_ctc, targets_flat, feat_lengths, tgt_lengths)

        # ---- Backward pass ----
        optimizer.zero_grad()   # clear old gradients
        loss.backward()         # compute new gradients

        # Gradient clipping: prevents exploding gradients in RNNs
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()        # update weights

        total_loss += loss.item()
        num_batches += 1

        # Print progress every 10 batches
        if (batch_idx + 1) % 10 == 0:
            print(f"  Epoch {epoch} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

    avg_loss = total_loss / num_batches
    print(f"\n==> Epoch {epoch}/{NUM_EPOCHS} complete | Avg Loss: {avg_loss:.4f}\n")

# ============================================================
# SAVE MODEL
# ============================================================

torch.save({
    'model_state_dict' : model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch'            : NUM_EPOCHS,
    'loss'             : avg_loss,
    'config'           : {
        'hidden_size' : HIDDEN_SIZE,
        'num_layers'  : NUM_LAYERS,
    }
}, SAVE_PATH)

print(f"Model saved to {SAVE_PATH}")