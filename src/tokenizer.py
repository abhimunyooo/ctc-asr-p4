# ============================================================
# tokenizer.py
# ============================================================
# What is a tokenizer?
#   CTC works at the CHARACTER level.
#   Every letter (a-z), space, and a special <blank> token
#   gets assigned an integer ID.
#
# Why do we need <blank>?
#   CTC uses a special blank token to:
#     - separate repeated characters (e.g. "ll" in "hello")
#     - fill in frames where no character is being spoken
#
# Example:
#   "hello" -> [7, 4, 11, 11, 14]   (indices for h,e,l,l,o)
# ============================================================

# The vocabulary: all lowercase letters + space
VOCAB = list("abcdefghijklmnopqrstuvwxyz ")

# Add the blank token at the END (common convention)
BLANK_TOKEN = "<blank>"
VOCAB.append(BLANK_TOKEN)

# Build lookup dictionaries
# char_to_idx: letter -> integer   e.g. 'a' -> 0
# idx_to_char: integer -> letter   e.g. 0 -> 'a'
char_to_idx = {char: idx for idx, char in enumerate(VOCAB)}
idx_to_char = {idx: char for idx, char in enumerate(VOCAB)}

# The blank token's index (used in CTC loss)
BLANK_IDX = char_to_idx[BLANK_TOKEN]

# Total number of tokens (vocab size)
VOCAB_SIZE = len(VOCAB)


def encode(text):
    """
    Convert a text string into a list of integer indices.
    Example: encode("hi") -> [7, 8]
    """
    text = text.lower().strip()
    indices = []
    for char in text:
        if char in char_to_idx:
            indices.append(char_to_idx[char])
        # If character not in vocab (e.g. punctuation), skip it
    return indices


def decode(indices):
    """
    Convert a list of integer indices back into a string.
    Skips the blank token automatically.
    Example: decode([7, 8]) -> "hi"
    """
    chars = []
    for idx in indices:
        if idx == BLANK_IDX:
            continue  # skip blank tokens
        chars.append(idx_to_char[idx])
    return "".join(chars)


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    print(f"Vocab size : {VOCAB_SIZE}")
    print(f"Blank index: {BLANK_IDX}")

    test_text = "hello world"
    encoded = encode(test_text)
    decoded = decode(encoded)

    print(f"\nOriginal : {test_text}")
    print(f"Encoded  : {encoded}")
    print(f"Decoded  : {decoded}")
    print(f"Match    : {test_text == decoded}")