
import argparse
import json
from pathlib import Path
import random
import time
import torch
from torch.utils.data import DataLoader
from dataset import SCANDataset, load_examples, build_tokenizer, make_splits, TRAIN_PATH, TEST_PATH
from evaluate import evaluate_loss, evaluate_accuracy
from model import MiniLLM


parser = argparse.ArgumentParser()
parser.add_argument("--n_layer", type=int, default=2)
parser.add_argument("--d_model", type=int, default=192)
parser.add_argument("--n_head", type=int, default=4)
parser.add_argument("--split", choices=["small", "large"], default="small")
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--eval_every", type=int, default=250)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--pe_type", choices=["sinusoidal", "learned", "none"], default="sinusoidal")
parser.add_argument("--resume", action="store_true")
args = parser.parse_args()

pe_tag = "" if args.pe_type == "sinusoidal" else f"_{args.pe_type}"
run_name = f"L{args.n_layer}_D{args.d_model}_{args.split}{pe_tag}_seed{args.seed}"

ckpt_dir = Path("checkpoints")
ckpt_dir.mkdir(parents=True, exist_ok=True)
res_dir = Path("results")
res_dir.mkdir(parents=True, exist_ok=True)

best_path = ckpt_dir / f"{run_name}_best.pt"
last_path = ckpt_dir / f"{run_name}_last.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(args.seed)
torch.manual_seed(args.seed)

train = load_examples(TRAIN_PATH)
test = load_examples(TEST_PATH)
tokenizer = build_tokenizer(train, test)
val_data, train_large, train_small = make_splits(train)

train_data = train_small if args.split == "small" else train_large

train_loader = DataLoader(SCANDataset(train_data, tokenizer),
                          batch_size=args.batch_size, shuffle=True)
val_loader = DataLoader(SCANDataset(val_data, tokenizer),
                        batch_size=args.batch_size)
train_eval_loader = DataLoader(SCANDataset(train_data[:1000], tokenizer),
                               batch_size=args.batch_size)

model = MiniLLM(vocab_size=tokenizer.vocab_size, d_model=args.d_model, n_head=args.n_head, n_layer=args.n_layer, pe_type=args.pe_type).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

params = model.count_parameters()

start_step = 0
history = []
best_loss = float("inf")
prev_time = 0.0

if args.resume and last_path.exists():

    ckpt = torch.load(last_path, map_location="cpu")

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    start_step = ckpt["step"]
    history = ckpt["history"]
    best_loss = ckpt["best_loss"]
    prev_time = ckpt["elapsed"]

    print(f"resumed from {last_path} at step {start_step}")
elif args.resume:
    print(f"no checkpoint at {last_path}, starting from scratch")

print(f"run: {run_name} | device: {device} | parameters: {params:,} | train examples: {len(train_data):,}")


t0 = time.time()
data_iter = iter(train_loader)

for step in range(start_step + 1, args.steps + 1):
    try:
        x, y = next(data_iter)
    except StopIteration:
        data_iter = iter(train_loader)
        x, y = next(data_iter)
    x, y = x.to(device), y.to(device)

    model.train()
    logits, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % args.eval_every == 0 or step == args.steps:
        train_loss = evaluate_loss(model, train_eval_loader, device)
        val_loss = evaluate_loss(model, val_loader, device)
        val_acc = evaluate_accuracy(model, val_data[:200], tokenizer, device)["exact_match"]
        elapsed = prev_time + time.time() - t0

        history.append({
            "step": step,
            "train_loss": train_loss,
            "val_id_loss": val_loss,
            "val_id_exact_match": val_acc,
            "elapsed": elapsed,
        })

        improved = val_loss < best_loss
        if improved:
            best_loss = val_loss
            torch.save({"model": model.state_dict(), "step": step, "val_id_loss": val_loss}, best_path)

        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "history": history,
            "best_loss": best_loss,
            "elapsed": elapsed,
        }, last_path)

        star = "***" if improved else ""
        print(f"step {step} | train loss {train_loss:.4f} | val_id loss {val_loss:.4f} | val_id exact {val_acc:.1f}% | {elapsed:.0f}s{star}")

total_time = prev_time + time.time() - t0

best = torch.load(best_path, map_location=device)
model.load_state_dict(best["model"])

reloaded_loss = evaluate_loss(model, val_loader, device)

#checking the equality of loss after reloading

assert torch.isclose(
    torch.tensor(reloaded_loss),
    torch.tensor(best["val_id_loss"]),
    atol=1e-08,
    rtol=0.0001,
), f"Reloaded loss {reloaded_loss} != saved best loss {best['val_id_loss']}, issue occured!"

print('\n')
print(f"evaluating best checkpoint (step {best['step']}) on val_id and test_ood...")

val_res = evaluate_accuracy(model, val_data, tokenizer, device, batch_size=256)
test_res = evaluate_accuracy(model, test, tokenizer, device, batch_size=256)

rows = [
    ("parameters", f"{params:,}"),
    ("train time", f"{total_time:.0f}s"),
    ("best val_id loss", f"{best['val_id_loss']:.4f}"),
    ("val_id exact match", f"{val_res['exact_match']:.2f}%"),
    ("test_ood exact match", f"{test_res['exact_match']:.2f}%"),
    ("test_ood token acc", f"{test_res['token_acc']:.2f}%"),
]

print('\n')
print(f' ****{run_name}**** ')
for name, val in rows:
    print(f"{name}: {val}")

def collect(preds, n, errors_only):
    records = []
    for cmd, target, pred in preds:
        if errors_only and pred == target:
            continue

        records.append({
            "input": " ".join(cmd),
            "target": " ".join(target),
            "pred": " ".join(pred),
            "correct": pred == target,
        })

        if len(records) == n:
            break
    return records


config = dict(vars(args))
config["run_name"] = run_name

results = {
    "config": config,
    "n_params": params,
    "train_time_sec": total_time,
    "best_step": best["step"],
    "best_val_id_loss": best["val_id_loss"],
    "history": history,
    "metrics": {
        "val_id_exact_match": val_res["exact_match"],
        "val_id_token_acc": val_res["token_acc"],
        "test_ood_exact_match": test_res["exact_match"],
        "test_ood_token_acc": test_res["token_acc"],
    },
    "test_ood_samples": collect(test_res["predictions"], 20, errors_only=False),
    "test_ood_errors": collect(test_res["predictions"], 50, errors_only=True),
    "val_id_errors": collect(val_res["predictions"], 20, errors_only=True),
}

res_file = res_dir / f"{run_name}.json"
with open(res_file, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nsaved {res_file}")
