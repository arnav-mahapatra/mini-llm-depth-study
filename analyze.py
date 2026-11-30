import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from dataset import load_examples, build_tokenizer, make_splits, TRAIN_PATH, TEST_PATH
from evaluate import evaluate_accuracy
from model import MiniLLM

RESULTS_DIR = Path("results")
CKPT_DIR = Path("checkpoints")
PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

run_files = {
    "L2_D192_small_seed42": ("2L Small", 2, 192),
    "L2_D192_large_seed42": ("2L Large", 2, 192),
    "L4_D136_small_seed42": ("4L Small", 4, 136),
    "L4_D136_large_seed42": ("4L Large", 4, 136),
}

results = {}
for run_name, (label, _, _) in run_files.items():
    with open(RESULTS_DIR / f"{run_name}.json") as f:
        results[label] = json.load(f)

print("model, params, best step, val_id loss, val_id exact, ood exact, ood token")

for label, r in results.items():
    m = r["metrics"]

    print(
        f"{label}, {r['n_params']:,}, {r['best_step']}, "
        f"{r['best_val_id_loss']:.4f}, "
        f"{m['val_id_exact_match']:.2f}%, "
        f"{m['test_ood_exact_match']:.2f}%, "
        f"{m['test_ood_token_acc']:.2f}%"
    )

plt.figure()
for label, r in results.items():
    steps = [h["step"] for h in r["history"]]
    losses = [h["val_id_loss"] for h in r["history"]]
    plt.plot(steps, losses, label=label)

plt.xlabel("step")
plt.ylabel("val_id loss")
plt.title("in_distribution validation loss")
plt.legend()
plt.savefig(PLOTS_DIR / "val_loss.png")
plt.close()


plt.figure()
for label, r in results.items():
    steps = [h["step"] for h in r["history"]]
    accs = [h["val_id_exact_match"] for h in r["history"]]
    plt.plot(steps, accs, label=label)

plt.xlabel("step")
plt.ylabel("val_id exact match (%, first 200 examples)")
plt.title("in-distribution exact match")
plt.legend()
plt.savefig(PLOTS_DIR / "val_exact_match.png")
plt.close()

labels = list(results.keys())
metric_names = ["val_id_exact_match", "test_ood_token_acc", "test_ood_exact_match"]
width = 0.25
x = np.arange(len(labels))

plt.figure()

for j, name in enumerate(metric_names):
    values = [results[label]["metrics"][name] for label in labels]
    bars = plt.bar(x + j * width, values, width=width, label=name)
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=7)

plt.xticks(x + width, labels)
plt.xlabel("model")
plt.ylabel("percent %")
plt.title("in-distribution vs out-of-distribution")
plt.ylim(0, 120)
plt.legend(loc="upper center", ncol=3, fontsize="small")
plt.savefig(PLOTS_DIR / "id_vs_ood.png")
plt.close()


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nrunning evals on device: {device}")
train = load_examples(TRAIN_PATH)
test = load_examples(TEST_PATH)
tok = build_tokenizer(train, test)
val_data, _, _ = make_splits(train)

bins = [(1, 8, "1-8"), (9, 16, "9-16"), (17, 24, "17-24"), (25, 60, "25+")]
bin_names = [b[2] for b in bins]

plt.figure()
print('\n')
print(" EXPERIMENT 1 :  val_id exact match by target action length")
print(f"model {' '.join(bin_names)}")

all_preds = {}
for run_name, (label, n_layer, d_model) in run_files.items():
    model = MiniLLM(vocab_size=tok.vocab_size, d_model=d_model, n_head=4, n_layer=n_layer).to(device)

    ckpt = torch.load(CKPT_DIR / f"{run_name}_best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])

    val_preds = evaluate_accuracy(model, val_data, tok, device, batch_size=256)["predictions"]
    test_preds = evaluate_accuracy(model, test, tok, device, batch_size=256)["predictions"] if "Large" in label else []

    all_preds[label] = (val_preds, test_preds)

    accs = []
    for lo, hi, _ in bins:

        bucket = []

        for _, target, pred in val_preds:
          if lo <= len(target) and len(target) <= hi:
            bucket.append(pred == target)
        acc = 100.0 * sum(bucket) / len(bucket) if bucket else 0.0

        accs.append(acc)

    print(f"{label} " + " ".join(f"{a:.1f}%" for a in accs))
    plt.plot(bin_names, accs, marker="o", label=label)

plt.xlabel("target action sequence length (tokens)")
plt.ylabel("val_id exact match (%)")
plt.title("accuracy vs target action length")
plt.ylim(0, 105)
plt.legend()
plt.savefig(PLOTS_DIR / "accuracy_by_length.png")
plt.close()


modifiers = ["twice", "thrice", "around", "opposite", "after", "and"]

print('\n')
print("EXPERIMENT 2: accuracy by compositional modifier (val_id exact / test_ood token)")
print("modifier, 2L Large ID, 4L Large ID, 2L Large OOD tok, 4L Large OOD tok")

for mod in modifiers:
    row = []
    for label in ["2L Large", "4L Large"]:
        val_preds, _ = all_preds[label]

        subset = []

        for cmd, target, pred in val_preds:
            if mod in cmd:
              subset.append(pred == target)

        row.append(100.0 * sum(subset) / len(subset))

    for label in ["2L Large", "4L Large"]:
        _, test_preds = all_preds[label]
        correct_tok, total_tok = 0, 0
        for cmd, target, pred in test_preds:
            if mod in cmd:
                for i in range(max(len(target), len(pred))):
                    t = target[i] if i < len(target) else None
                    p = pred[i] if i < len(pred) else None
                    if t == p:
                        correct_tok += 1
                    total_tok += 1
        row.append(100.0 * correct_tok / total_tok)

    print(f"{mod} {row[0]:.1f}% {row[1]:.1f}% {row[2]:.1f}% {row[3]:.1f}%")

print('\n')
print(f"saved plots to {PLOTS_DIR}/")
