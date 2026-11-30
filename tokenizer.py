
# declaring the ids for the special tokens which would never change.

PAD, BOS, SEP, EOS = 0, 1, 2, 3
SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<SEP>", "<EOS>"]


class Tokenizer:
    def __init__(self, in_words, out_words):
        tokens = SPECIAL_TOKENS + sorted(in_words) + sorted(out_words)
        self.stoi = {tok: i for i, tok in enumerate(tokens)}
        self.itos = {i: tok for tok, i in self.stoi.items()}
        self.vocab_size = len(tokens)

    def encode(self, words):
        return [self.stoi[w] for w in words]

    def decode(self, ids):
        words = []
        for i in ids:
            if i == EOS:
                break
            if i == PAD or i == BOS:
                continue
            words.append(self.itos[i])
        return words
