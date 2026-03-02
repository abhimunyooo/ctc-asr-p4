# ============================================================
# metrics.py
# ============================================================
# How do we measure how good our ASR model is?
#
# Two standard metrics:
#
# WER — Word Error Rate
#   Measures errors at the WORD level.
#   "hello world" vs "helo world" -> 1 substitution / 2 words = 50% WER
#
# CER — Character Error Rate
#   Measures errors at the CHARACTER level.
#   "hello" vs "helo" -> 1 deletion / 5 chars = 20% CER
#
# Both use edit distance (Levenshtein distance):
#   The minimum number of insertions, deletions, substitutions
#   needed to turn one string into another.
#
# Lower is better. Perfect = 0%.
# ============================================================


def edit_distance(seq1, seq2):
    """
    Compute the Levenshtein edit distance between two sequences.
    Works for both lists of words and lists of characters.

    This uses dynamic programming — builds a 2D table.

    Example:
        edit_distance(['hello', 'world'], ['hello', 'there'])
        = 1 substitution
    """
    m, n = len(seq1), len(seq2)

    # dp[i][j] = edit distance between seq1[:i] and seq2[:j]
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Base cases: transforming empty string
    for i in range(m + 1):
        dp[i][0] = i  # delete i items from seq1
    for j in range(n + 1):
        dp[0][j] = j  # insert j items from seq2

    # Fill the table
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                dp[i][j] = dp[i-1][j-1]      # no change needed
            else:
                dp[i][j] = 1 + min(
                    dp[i-1][j],    # deletion
                    dp[i][j-1],    # insertion
                    dp[i-1][j-1]   # substitution
                )

    return dp[m][n]


def compute_wer(reference, hypothesis):
    """
    Compute Word Error Rate between reference and hypothesis.

    WER = (Substitutions + Deletions + Insertions) / len(reference_words)

    Args:
        reference  : str, the ground truth transcript
        hypothesis : str, the model's predicted transcript

    Returns:
        wer : float (0.0 = perfect, 1.0 = completely wrong)
    """
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()

    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0

    distance = edit_distance(ref_words, hyp_words)
    wer = distance / len(ref_words)
    return wer


def compute_cer(reference, hypothesis):
    """
    Compute Character Error Rate between reference and hypothesis.

    CER = edit_distance(chars) / len(reference_chars)

    Args:
        reference  : str, the ground truth transcript
        hypothesis : str, the model's predicted transcript

    Returns:
        cer : float (0.0 = perfect, 1.0 = completely wrong)
    """
    ref_chars = list(reference.lower())
    hyp_chars = list(hypothesis.lower())

    if len(ref_chars) == 0:
        return 0.0 if len(hyp_chars) == 0 else 1.0

    distance = edit_distance(ref_chars, hyp_chars)
    cer = distance / len(ref_chars)
    return cer


def compute_batch_wer(references, hypotheses):
    """
    Compute average WER over a list of reference/hypothesis pairs.

    Args:
        references  : list of str
        hypotheses  : list of str

    Returns:
        avg_wer : float
    """
    total_wer = sum(compute_wer(r, h) for r, h in zip(references, hypotheses))
    return total_wer / len(references)


def compute_batch_cer(references, hypotheses):
    """
    Compute average CER over a list of reference/hypothesis pairs.
    """
    total_cer = sum(compute_cer(r, h) for r, h in zip(references, hypotheses))
    return total_cer / len(references)


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    ref = "the cat sat on the mat"
    hyp = "the cat sat on the map"   # one wrong word: "mat" -> "map"

    wer = compute_wer(ref, hyp)
    cer = compute_cer(ref, hyp)

    print(f"Reference : '{ref}'")
    print(f"Hypothesis: '{hyp}'")
    print(f"\nWER : {wer:.2%}   (1 wrong word out of 6)")
    print(f"CER : {cer:.2%}   (1 wrong char out of {len(ref)} chars)")

    print("\n--- Perfect match ---")
    print(f"WER : {compute_wer(ref, ref):.2%}")
    print(f"CER : {compute_cer(ref, ref):.2%}")