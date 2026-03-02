# ============================================================
# evaluate.py
# ============================================================
# After training, we test the model on unseen data.
# We compare:
#   - Greedy decoding   (fast)
#   - Beam decoding     (better, slower)
#
# For each, we compute WER and CER.
# ============================================================

import torch
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model import build_model
from dataset import get_dataloader
from decoder import greedy_decode, beam_search_decode_batch
from metrics import compute_batch_wer, compute_batch_cer
from tokenizer import decode as token_decode, BLANK_IDX

# ============================================================
# CONFIG
# ============================================================
DATA_ROOT   = "./data"
TEST_SPLIT  = "test-clean"
MAX_SAMPLES = 100
BATCH_SIZE  = 8
CHECKPOINT  = "./checkpoints/model.pt"
BEAM_WIDTHS = [1, 3, 5, 10]   # we'll compare these

# ============================================================
# LOAD MODEL
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

checkpoint = torch.load(CHECKPOINT, map_location=device)
config = checkpoint.get('config', {'hidden_size': 256, 'num_layers': 2})

model = build_model(
    hidden_size = config['hidden_size'],
    num_layers  = config['num_layers'],
)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()   # inference mode (disables dropout)
print("Model loaded.\n")

# ============================================================
# LOAD TEST DATA
# ============================================================

print(f"Loading test set ({MAX_SAMPLES} samples)...")
test_loader = get_dataloader(
    root        = DATA_ROOT,
    url         = TEST_SPLIT,
    batch_size  = BATCH_SIZE,
    max_samples = MAX_SAMPLES,
    download    = True,
    shuffle     = False,
)

# ============================================================
# RUN EVALUATION
# ============================================================

all_references  = []
all_log_probs   = []   # store for beam search comparison

print("Running inference...\n")

with torch.no_grad():  # no gradients needed at evaluation time
    for features, targets, feat_lengths, tgt_lengths in test_loader:
        features = features.to(device)

        # Get model output
        log_probs = model(features)  # [B, T, vocab]

        # Decode reference transcripts
        for i in range(targets.shape[0]):
            ref_tokens = targets[i, :tgt_lengths[i]].tolist()
            ref_text   = token_decode(ref_tokens)
            all_references.append(ref_text)

        # Store log-probs for decoding
        all_log_probs.append(log_probs.cpu())

# Concatenate all batches
# Can't easily concat variable-length sequences, so process per batch
print("=" * 50)
print("EVALUATION RESULTS")
print("=" * 50)

# Greedy decode
greedy_preds = []
for batch_log_probs in all_log_probs:
    preds = greedy_decode(batch_log_probs)
    greedy_preds.extend(preds)

greedy_wer = compute_batch_wer(all_references, greedy_preds)
greedy_cer = compute_batch_cer(all_references, greedy_preds)

print(f"\nGreedy Decoding:")
print(f"  WER : {greedy_wer:.2%}")
print(f"  CER : {greedy_cer:.2%}")

# Beam search with different widths
print(f"\nBeam Search:")
print(f"{'Beam Width':>12} | {'WER':>8} | {'CER':>8}")
print("-" * 35)

for beam_width in BEAM_WIDTHS:
    beam_preds = []
    for batch_log_probs in all_log_probs:
        preds = beam_search_decode_batch(batch_log_probs, beam_width=beam_width)
        beam_preds.extend(preds)

    wer = compute_batch_wer(all_references, beam_preds)
    cer = compute_batch_cer(all_references, beam_preds)
    print(f"{beam_width:>12} | {wer:>7.2%} | {cer:>7.2%}")

# Show a few example predictions
print("\n--- Sample Predictions ---")
for i in range(min(5, len(all_references))):
    print(f"\nReference : {all_references[i]}")
    print(f"Greedy    : {greedy_preds[i]}")