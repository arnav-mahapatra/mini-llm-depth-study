
import random
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizer import Tokenizer, PAD, BOS, SEP, EOS
from inspect_scan import load_examples, TRAIN_PATH, TEST_PATH


def build_tokenizer(train, test):
  #ensuring that the test words are never unknown.
    in_words = set()
    out_words = set()
    for in_ , out_ in train + test:
        in_words.update(in_)
        out_words.update(out_)
    return Tokenizer(in_words, out_words)

random.seed(42)

def make_splits(train, val_size=1000, small_size=2000):

    shuffled = train[:]
    random.shuffle(shuffled)

    val_id = shuffled[:val_size]
    train_large = shuffled[val_size:]

    jump_ex = [ex for ex in train_large if ex[0] == ["jump"]]
    other_ex = [ex for ex in train_large if ex[0] != ["jump"]]

    n_jump = round(small_size * len(jump_ex) / len(train_large))

    train_small = random.sample(jump_ex, n_jump) + random.sample(other_ex, small_size - n_jump)
    random.shuffle(train_small)

    return val_id, train_large, train_small

class SCANDataset(Dataset):
    def __init__(self, examples, tokenizer, max_len=64):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        in_words, out_words = self.examples[idx]

        ##### <BOS> command <SEP> actions <EOS>, then pad up to max_len
        ids = [BOS] + self.tokenizer.encode(in_words) + [SEP] + self.tokenizer.encode(out_words) + [EOS]
        sep_pos = len(in_words) + 1
        ids = ids + [PAD] * (self.max_len - len(ids))
        ids = torch.tensor(ids)  # (max_len,)

        # shift by one: at each position the model predicts the next token
        x = ids[:-1]  # (max_len - 1,)
        y = ids[1:].clone()  # clone, ensuring that masking of y later doesn't change x (might save from incorrect data! )

        # no loss on the command or <SEP> (y[:sep_pos]) and none on padding
        y[:sep_pos] = -100
        y[y == PAD] = -100
        return x, y


if __name__ == "__main__":
    train = load_examples(TRAIN_PATH)
    test = load_examples(TEST_PATH)
    tokenizer = build_tokenizer(train, test)
    print("vocabulary size : ", tokenizer.vocab_size)

    val_id, train_large, train_small = make_splits(train)

    for name, split in [("val_id", val_id), ("train_large", train_large), ("train_small", train_small)]:
        n_jump = 0
        for ex in split:
          if ex[0] == ["jump"]:
            n_jump += 1
        print(f"{name} : {len(split)} examples | {n_jump} single jump in commands ({100 * n_jump / len(split):.1f}%)")

    # look at one batch to check the masking lines up
    loader = DataLoader(SCANDataset(train_small, tokenizer), batch_size=4, shuffle=False)
    x, y = next(iter(loader))
    print('\n')
    print("batch shapes:", x.shape, y.shape)

    for b in range(x.shape[0]):
        print('\n')
        print("example", b)
        print("x:", " ".join(tokenizer.decode(x[b].tolist())))
        # decode() would stop at <EOS>, so read itos directly to show it
        y_tokens = []

        for i in y[b].tolist():
          if i != -100:
            y_tokens.append(tokenizer.itos[i])

        print("y:", " ".join(y_tokens)) #notice the other way to decode here
