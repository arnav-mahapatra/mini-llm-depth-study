# Mini-LLM Depth Study: Compositional Generalization on SCAN

A from-scratch, minimalist PyTorch investigation into how **transformer depth vs. width** affects **in-distribution (ID)** learning versus **out-of-distribution (OOD) compositional generalization** under a fixed parameter budget (~895k parameters).

---

## 1. Research Question & Benchmark

**Core Question:** When parameter count is held roughly constant, does a **deep & narrow** decoder-only transformer generalize better to unseen compositional combinations than a **shallow & wide** one?

### Dataset: SCAN (`addprim_jump`)
* **Source:** Brenden Lake & Marco Baroni (2018), *Generalization without Systematicity: On the Compositional Skills of Sequence-to-Sequence Recurrent Networks* (`add_prim_split`).
* **Task:** Translate natural-language navigation commands (e.g., `jump around left twice and walk opposite right`) into discrete action sequences (`I_TURN_LEFT I_JUMP ...`).
* **Compositional Split (`addprim_jump`):**
  * During training, the primitive verb `jump` appears **only in isolation** (`IN: jump OUT: I_JUMP`), accounting for ~10% of training examples so the model learns the atomic word-to-action mapping.
  * Every other primitive (`walk`, `run`, `look`, `turn`) appears freely with compositional modifiers (`twice`, `thrice`, `around`, `opposite`, `after`, `and`, `left`, `right`).
  * The OOD test set (`7,706` examples) evaluates composed commands containing `jump` alongside those modifiers (e.g., `jump twice`, `jump opposite left after walk`).

### Data Splits
| Split | Size | Composition | Purpose |
| :--- | :---: | :--- | :--- |
| `train_large` | 13,670 | Full training split minus validation (`~10%` atomic `jump`) | High-data training regime |
| `train_small` | 2,000 | Stratified subsample preserving exact `~10%` atomic `jump` ratio | Low-data regime (tests overfitting vs. depth) |
| `val_id` | 1,000 | Held-out in-distribution validation set | Model selection & ID accuracy |
| `test_ood` | 7,706 | Composed `jump` commands | Systematic compositional generalization |

---

## 2. Architectural & Engineering Decisions

The model (`MiniLLM` in `model.py`) is implemented in clean, modular PyTorch without external Hugging Face wrappers, following a Karpathy-style GPT architecture adapted for sequence-to-sequence command execution:

1. **Decoder-Only Prefix-LM Formulation (`SCANDataset`):**
   * Sequences are formatted as `<BOS> <command_tokens> <SEP> <action_tokens> <EOS>` and padded with `<PAD>` up to `max_len = 64`.
   * Loss (`CrossEntropyLoss(ignore_index=-100)`) is masked over `<BOS>`, `<command_tokens>`, `<SEP>`, and `<PAD>` so gradients optimize strictly on action generation.
2. **Vocabulary & Tokenization (`tokenizer.py`):**
   * Compact word-level vocabulary of **23 tokens**: 4 special tokens (`<PAD>=0`, `<BOS>=1`, `<SEP>=2`, `<EOS>=3`), 13 input command words, and 6 output action tokens.
3. **Context Window (`max_len = 64`):**
   * Exploratory inspection (`inspect_scan.py`) verified that the longest combined sequence across the entire SCAN `addprim_jump` dataset is **59 tokens** (shortest: 5, mean: ~22.6). Setting `max_len = 64` covers 100% of examples with zero truncation while keeping attention matrices tiny ($64 \times 64$).
4. **Parameter-Matched Iso-Capacity Configurations:**
   * **Shallow & Wide (`2L`):** `n_layer = 2`, `d_model = 192`, `n_head = 4` (`d_head = 48`) $\rightarrow$ **893,568 parameters**.
   * **Deep & Narrow (`4L`):** `n_layer = 4`, `d_model = 136`, `n_head = 4` (`d_head = 34`) $\rightarrow$ **896,240 parameters** (within 0.3% parameter parity).
5. **Pre-LayerNorm Residual Blocks & Weight Tying:**
   * Uses **Pre-LN** (`LayerNorm` before Causal Self-Attention and MLP) for stable gradient flow across deeper layers without learning rate warmup.
   * **MLP:** $4 \times d_{\text{model}}$ expansion with `GELU` activation.
   * **Weight Tying:** The output projection (`lm_head`, `bias=False`) shares weights with the token embedding table (`wte`), avoiding redundant parameters on a 23-token vocabulary.
   * **Embedding Scaling:** Token embeddings are scaled by $\sqrt{d_{\text{model}}}$ prior to adding positional encodings so token signal magnitude matches unit-variance sinusoidal waves.
6. **Positional Encoding & Ablation Support (`--pe_type`):**
   * Default uses fixed **sinusoidal positional encodings** (`register_buffer("pe", ...)`), plus native CLI support for `--pe_type learned` (`nn.Embedding(max_len, d_model)`) and `--pe_type none` (NoPE) to isolate the role of positional representations in OOD failure.
7. **Optimization & Batched Length-Grouped Inference:**
   * **Training:** `AdamW` (`lr = 3e-4`, `weight_decay = 0.01`), batch size `64`, global gradient norm clipping at `1.0`, checkpointing the lowest `val_id` loss.
   * **Evaluation (`evaluate.py`):** Groups evaluation prompts by identical command length so greedy autoregressive decoding runs in padded-free batches (`batch_size = 256`) with early stopping once all sequences emit `<EOS>`.

---

## 3. Repository Structure

```text
mini-llm-depth-study/
├── inspect_scan.py      # Auto-downloads SCAN addprim_jump & prints dataset/length stats
├── tokenizer.py         # Deterministic 23-token word-level encoder/decoder
├── dataset.py           # Stratified splits & causal next-token loss masking (-100)
├── model.py             # MiniLLM (Pre-LN Transformer, weight tying, sinusoidal/learned/none PE)
├── evaluate.py          # Weighted token loss & length-grouped batched greedy decoding
├── train.py             # CLI training loop, checkpoint resume, & JSON metric logging
├── analyze.py           # Generates summary tables, training curves, length & modifier breakdowns
├── results/             # Saved JSON metrics, histories, and sample predictions per run
├── plots/               # Generated PNG figures (val_loss, val_exact_match, id_vs_ood, etc.)
└── README.md            # Project documentation
```

---

## 4. Core Results & Key Findings

### Primary Depth vs. Data Matrix (6,000 steps, `seed=42`)
| Model | Architecture | Parameters | Best Step | `val_id` Loss | `val_id` Exact Match | `test_ood` Exact Match | `test_ood` Token Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2L Small** | 2L, $d=192$ | 893,568 | 3,000 | 0.2584 | 64.90% | 0.00% | ~31.0% |
| **4L Small** | 4L, $d=136$ | 896,240 | 4,000 | 0.1456 | 79.10% | 0.00% | ~31.5% |
| **2L Large** | 2L, $d=192$ | 893,568 | 5,750 | 0.0980 | 87.30% | 0.00% | ~32.2% |
| **4L Large** | 4L, $d=136$ | 896,240 | 6,000 | **0.0398** | **94.70%** | **0.00%** | ~33.1% |

### Takeaways
1. **Depth Strongly Accelerates In-Distribution Compositional Reasoning:**
   * At identical parameter budgets (~895k), doubling depth from 2 to 4 layers improves `val_id` exact match by **+14.2 percentage points** in the low-data regime (`79.10%` vs. `64.90%`) and **+7.4 percentage points** in the high-data regime (`94.70%` vs. `87.30%`), while cutting validation cross-entropy loss by more than half (`0.0398` vs. `0.0980`).
   * Deeper attention stacks compose nested modifiers (`around`, `opposite`, `after`, `twice`/`thrice`) more reliably across longer action sequences.
2. **In-Distribution Mastery Does Not Yield Zero-Shot Primitive Generalization (`0.00%` OOD):**
   * Despite reaching `94.70%` exact match on held-out in-distribution commands, **every architecture scores `0.00%` exact match on `test_ood`**.
   * Because `jump` is only ever observed at position index `1` (`<BOS> jump <SEP> I_JUMP`) during training while action tokens start at index `3`, standard decoder-only transformers with absolute positional encodings overfit positional slots and verb-specific routing rather than learning a position-invariant symbolic substitution rule (`jump` $\leftrightarrow$ `walk`/`run`/`look`).

---

## 5. Reproducing the Experiments

### Setup
```bash
pip install torch numpy matplotlib
python inspect_scan.py   # Downloads SCAN addprim_jump into data/
```

### 1. Core Depth $\times$ Data Runs (`seed=42`)
```bash
python train.py --n_layer 2 --d_model 192 --split small --steps 6000 --seed 42
python train.py --n_layer 2 --d_model 192 --split large --steps 6000 --seed 42
python train.py --n_layer 4 --d_model 136 --split small --steps 6000 --seed 42
python train.py --n_layer 4 --d_model 136 --split large --steps 6000 --seed 42
```

### 2. Multi-Seed Stability Runs (`seeds 123, 456`)
```bash
python train.py --n_layer 2 --d_model 192 --split large --steps 6000 --seed 123
python train.py --n_layer 2 --d_model 192 --split large --steps 6000 --seed 456
python train.py --n_layer 4 --d_model 136 --split large --steps 6000 --seed 123
python train.py --n_layer 4 --d_model 136 --split large --steps 6000 --seed 456
```

### 3. Positional Encoding Ablation (`4L Large`)
```bash
python train.py --n_layer 4 --d_model 136 --split large --steps 6000 --seed 42 --pe_type learned
python train.py --n_layer 4 --d_model 136 --split large --steps 6000 --seed 42 --pe_type none
```

### 4. Generate Plots & Diagnostic Breakdowns
```bash
python analyze.py
```
