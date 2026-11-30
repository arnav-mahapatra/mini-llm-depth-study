import torch
from torch.utils.data import DataLoader
from tokenizer import BOS, SEP, EOS
from dataset import SCANDataset, load_examples, build_tokenizer, make_splits, TRAIN_PATH, TEST_PATH
from model import MiniLLM


def evaluate_loss(model, loader, device):

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            # loss is a mean over the unmasked tokens, so weight it by how many there were
            n_tokens = (y != -100).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens
    return total_loss / total_tokens


def evaluate_accuracy(model, examples, tokenizer, device, batch_size=64):
    model.eval()

    # prompts with the same command length can be stacked without any padding
    groups = {}

    for i, (in_words, out_words) in enumerate(examples):
        length = len(in_words)

        if length not in groups:
            groups[length] = []

        groups[length].append(i)

    preds = [None] * len(examples)  # filled by example index so the order matches `examples`

    for length in sorted(groups):

        indices = groups[length]
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]

            prompts = []

            for i in batch_idx:
                in_words = examples[i][0]
                prompts.append([BOS] + tokenizer.encode(in_words) + [SEP])

            prompts = torch.tensor(prompts, device=device)  # (b, prompt_len)
            prompt_len = prompts.size(1)

            generated = model.generate(prompts, max_new_tokens=60, eos_id=EOS)  # (b, prompt_len + new)
            generated = generated[:, prompt_len:]  # keep only the actions the model came up with
            for i, row in zip(batch_idx, generated.tolist()):
                preds[i] = tokenizer.decode(row)  # stops at <EOS>

    exact = 0
    token_correct = 0
    token_total = 0
    predictions = []
    for (in_words, out_words), pred_words in zip(examples, preds):
        if pred_words == out_words:
            exact += 1
        # position by position; a prediction that is too short loses the missing positions
        for p, t in zip(pred_words, out_words):
            if p == t:
                token_correct += 1
        token_total += len(out_words)
        predictions.append((in_words, out_words, pred_words))

    return {
        "exact_match": 100 * exact / len(examples),
        "token_acc": 100 * token_correct / token_total,
        "predictions": predictions,
    }


if __name__ == "__main__":

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train = load_examples(TRAIN_PATH)
    test_ood = load_examples(TEST_PATH)
    tokenizer = build_tokenizer(train, test_ood)
    val_id, train_large, train_small = make_splits(train)

    # untrained model, so everything should come out near chance
    model = MiniLLM(vocab_size=tokenizer.vocab_size).to(device)

    loader = DataLoader(SCANDataset(val_id[:200], tokenizer), batch_size=64)
    val_loss = evaluate_loss(model, loader, device)
    print(f"val_id loss on approx 200 examples: {val_loss:.3f}")

    for name, split in [("val_id", val_id), ("test_ood", test_ood)]:
        results = evaluate_accuracy(model, split[:200], tokenizer, device)
        print('\n')
        print(f"{name}: exact match {results['exact_match']:.1f}%, token acc {results['token_acc']:.1f}%")
        for in_words, out_words, pred_words in results["predictions"][:3]:
            print(f"  in:      {' '.join(in_words)}")
            print(f"  target:  {' '.join(out_words)}")
            print(f"  pred:    {' '.join(pred_words)}")
            print('\n')
