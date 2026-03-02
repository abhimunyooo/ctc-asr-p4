# ============================================================
# decoder.py
# ============================================================
# After the model outputs log-probs [T, vocab_size],
# we need to convert that into actual TEXT.
# This is called DECODING.
#
# Two approaches:
#
# 1. GREEDY DECODING (fast, simple)
#    At each time step, just pick the highest-probability token.
#    Then collapse repeated tokens and remove blanks.
#
#    Example output:   h h h _ e e l l _ _ o o
#    After collapse:   h e l o  (merge repeats)
#    Remove blank:     h e l o  -> "helo"  (wait, "hello" had 2 l's!)
#
#    The trick: only merge if consecutive — so "l _ l" stays "ll"
#    but "l l" becomes "l".
#
# 2. BEAM SEARCH DECODING (slower, better)
#    Instead of picking just the best at each step,
#    keep the TOP K candidates (beams) at each step.
#    More paths explored = better final result.
#
#    beam_width = 1 is equivalent to greedy.
#    beam_width = 5-10 usually gives better WER.
# ============================================================

import torch
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from tokenizer import BLANK_IDX, idx_to_char, VOCAB_SIZE


# ============================================================
# GREEDY DECODING
# ============================================================

def greedy_decode(log_probs):
    """
    Greedy decoding: at each time step, pick the best token.

    Args:
        log_probs : torch.Tensor [T, vocab_size]  or  [B, T, vocab_size]

    Returns:
        If input is [T, V]  -> single decoded string
        If input is [B,T,V] -> list of decoded strings
    """
    # Handle both single and batch input
    if log_probs.dim() == 2:
        return _greedy_decode_single(log_probs)
    else:
        return [_greedy_decode_single(log_probs[i]) for i in range(log_probs.shape[0])]


def _greedy_decode_single(log_probs):
    """
    Decode a single sequence [T, vocab_size] -> string.
    """
    # Step 1: At each time step, pick the token with highest probability
    best_tokens = torch.argmax(log_probs, dim=-1).tolist()  # [T]

    # Step 2: CTC Collapse rules:
    #   - Merge consecutive duplicate tokens
    #   - Remove blank tokens
    result = []
    prev_token = None

    for token in best_tokens:
        if token == prev_token:
            pass  # skip consecutive duplicate (CTC rule)
        elif token == BLANK_IDX:
            pass  # skip blank
        else:
            result.append(idx_to_char[token])
        prev_token = token

    return "".join(result)


# ============================================================
# BEAM SEARCH DECODING
# ============================================================

def beam_search_decode(log_probs, beam_width=5):
    """
    Beam search decoding.

    Keeps 'beam_width' best partial transcripts at each time step.
    More beams = better quality but slower.

    Args:
        log_probs  : torch.Tensor [T, vocab_size]  (single sample)
        beam_width : int, number of beams to keep

    Returns:
        best string (the highest-scoring complete transcript)
    """
    T, V = log_probs.shape
    probs = log_probs.exp()  # convert log-probs to probs for easier math

    # Each beam is: (score, [list of token ids])
    # We start with an empty sequence and score 1.0
    beams = [(0.0, [])]   # (cumulative log-prob, tokens so far)

    for t in range(T):
        # Expand all current beams
        new_beams = []

        for score, tokens in beams:
            for v in range(V):
                token_log_prob = log_probs[t, v].item()
                new_beams.append((score + token_log_prob, tokens + [v]))

        # Keep only the top beam_width candidates
        new_beams.sort(key=lambda x: x[0], reverse=True)
        beams = new_beams[:beam_width]

    # Best beam is the one with highest score
    best_score, best_tokens = beams[0]

    # Apply CTC collapse (same as greedy)
    result = []
    prev_token = None
    for token in best_tokens:
        if token == prev_token:
            pass
        elif token == BLANK_IDX:
            pass
        else:
            result.append(idx_to_char[token])
        prev_token = token

    return "".join(result)


def beam_search_decode_batch(log_probs, beam_width=5):
    """
    Beam search for a batch [B, T, V].
    Applies beam search to each sample individually.
    """
    results = []
    for i in range(log_probs.shape[0]):
        results.append(beam_search_decode(log_probs[i], beam_width))
    return results


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    # Fake log-probs: 10 time steps, vocab_size tokens
    T = 20
    fake_log_probs = torch.randn(T, VOCAB_SIZE)
    fake_log_probs = torch.log_softmax(fake_log_probs, dim=-1)

    greedy_result = greedy_decode(fake_log_probs)
    beam_result   = beam_search_decode(fake_log_probs, beam_width=5)

    print(f"Greedy result : '{greedy_result}'")
    print(f"Beam   result : '{beam_result}'")
    print("\n(Random input -> random output, just checking no crashes)")