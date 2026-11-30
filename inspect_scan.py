
from pathlib import Path
import os
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/brendenlake/SCAN/master/add_prim_split/"
TRAIN_FILE = "tasks_train_addprim_jump.txt"
TEST_FILE = "tasks_test_addprim_jump.txt"
TRAIN_PATH = Path("data") / TRAIN_FILE
TEST_PATH = Path("data") / TEST_FILE
SPECIAL_TOKENS = ["<BOS>", "<SEP>", "<EOS>"]

def download(filename):
    data_path = Path("data")
    data_path.mkdir(parents=True, exist_ok=True)
    file_path = data_path / filename

    if not file_path.is_file():
        print(f"File not present, Downloading {filename}")
        urllib.request.urlretrieve(BASE_URL + filename, file_path)

    return file_path

def load_examples(path):
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            in_part, out_part = line.split(" OUT: ")
            in_words = in_part.replace("IN: ", "").split()
            out_words = out_part.split()
            examples.append((in_words, out_words))
    return examples


def count_word(examples, word): # how many times the word shows up in the input sentences

  count = 0

  for in_words, out_words in examples:

    count += in_words.count(word)

  return count


def print_samples(path, word, n=5): # print the first n raw lines that contain the word

    shown = 0

    with open(path) as f:
        for line in f:
            if word in line.split(" OUT: ")[0].split():
                print("  ", line.strip())
                shown += 1
                if shown == n:
                    break

'''
note:
here why split the in line into words and not just check if word is in the line?
as ex:
jump  will be returned true if jumping or say jumped is there.
so, we do it to check the word precisely.

'''

if __name__ == "__main__":

    train_path = download(TRAIN_FILE)
    test_path = download(TEST_FILE)

    train = load_examples(train_path)
    test = load_examples(test_path)

    print('\n')
    print("**dataset size**")
    print("train examples:", len(train))
    print("test examples:", len(test))

    in_vocab = set()
    out_vocab = set()

    for in_words, out_words in train + test:
        in_vocab.update(in_words)
        out_vocab.update(out_words)


    print('\n')

    print("**vocabulary**")

    print(f"input words ({len(in_vocab)}):" ,sorted(in_vocab))
    print(f"output words ({len(out_vocab) }):" , sorted(out_vocab))
    print("special tokens:", SPECIAL_TOKENS)
    print("total vocab size:", len(in_vocab) + len(out_vocab) + len(SPECIAL_TOKENS))

    # sentence length = input words + output words + 3 special tokens

    lengths = []
    for in_words, out_words in train + test:
        lengths.append(len(in_words) + len(out_words) + len(SPECIAL_TOKENS))

    #printing the shortest, average and the longest lengths

    print('\n')
    print(f"shortest: {min(lengths)}")
    print(f"average: {sum(lengths) / len(lengths):.2f}")
    print(f"longest: {max(lengths)}")

    print('\n')
    print("for the word 'jump' : ")
    print("train count:", count_word(train, "jump"))
    print("test count:", count_word(test, "jump"))

    print('\n')
    print("train samples:")
    print_samples(train_path, "jump")
    print('\n')
    print("test samples:")
    print_samples(test_path, "jump")
