import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_encoding(max_len, d_model):
    # fixed positions from the original transformer paper, nothing to learn
    pos = torch.arange(max_len).unsqueeze(1)  # (max_len, 1)

    #calculating the various frequency scaling factors
    even_dims = torch.arange(0, d_model, 2)
    exponents = even_dims * (-math.log(10000.0) / d_model)
    div = torch.exp(exponents)

    pe = torch.zeros(max_len, d_model) # defining the positional encoding matrix (empty)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)

    # we filled even positions with sine values and the odd positions with cos values
    return pe


class CausalSelfAttention(nn.Module):   # multihead causal self attention module.
    def __init__(self, d_model, n_head, dropout, max_len):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)  # one linear layer to generate query, key and value matrices together.
        self.proj = nn.Linear(d_model, d_model) #projecting the attention output back to  the original embedding dimensions.
        self.attn_drop = nn.Dropout(dropout)  # dropout regularization
        self.resid_drop = nn.Dropout(dropout)

        # lower triangular mask: a token cannot attend to future tokens
        self.register_buffer("tril", torch.tril(torch.ones(max_len, max_len)))

    def forward(self, x):
        B, T, C = x.shape # batch_size, sequence_length, embedding dimension.
        hs = C // self.n_head  # head size

        q, k, v = self.qkv(x).split(C, dim=2)  # splitting qkv into query key and value matrices
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)

        wei = q @ k.transpose(-2, -1) * hs ** -0.5  # (B, nh, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1) # converting attention scores to probabilities summing to 1.
        wei = self.attn_drop(wei)

        out = wei @ v  # (B, nh, T, hs)
        out = out.transpose(1, 2).reshape(B, T, C)  # glue the heads back together
        return self.resid_drop(self.proj(out))  # (B, T, C)


class MLP(nn.Module): #FFN used inside each transformer block.

    def __init__(self, d_model, dropout):
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model) #expand embedding dims 4 times to facilitate processing.
        self.proj = nn.Linear(4 * d_model, d_model) #compress to original dims
        self.drop = nn.Dropout(dropout) #create a dropout layer.

    def forward(self, x):
        x = F.gelu(self.fc(x))  # (B, T, 4C)
        return self.drop(self.proj(x))  # (B, T, C)


class Block(nn.Module):
    def __init__(self, d_model, n_head, dropout, max_len):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, dropout, max_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x):
        # pre-ln: normalize before each sublayer, add the result back to the residual stream-> residual connection
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniLLM(nn.Module): # defining the complete language model.

    def __init__(self, vocab_size=23, d_model=192, n_head=4, n_layer=2, max_len=64, dropout=0.1, pe_type="sinusoidal"):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len # maximum supported seq length
        self.pe_type = pe_type

        self.wte = nn.Embedding(vocab_size, d_model) # token ids to vectors
        if pe_type == "sinusoidal":
            self.register_buffer("pe", sinusoidal_encoding(max_len, d_model))  # (max_len, d_model)
        elif pe_type == "learned":
            self.wpe = nn.Embedding(max_len, d_model)
        elif pe_type != "none":
            raise ValueError(f"unknown pe_type: {pe_type}")
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList()
        for _ in range(n_layer):
            self.blocks.append(Block(d_model, n_head, dropout, max_len))
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # weight tying: the output layer reuses the token embedding matrix.
        # -> fewer parameters
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear): #if linear layer
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding): # if embedding layer
            nn.init.normal_(module.weight, mean=0.0, std=0.02) # same normal distribution

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.wte(idx) * self.d_model ** 0.5
        if self.pe_type == "sinusoidal":
            pos_emb = self.pe[:T]
        elif self.pe_type == "learned":
            pos_emb = self.wpe(torch.arange(T, device=idx.device))
        else:
            pos_emb = 0
        x = tok_emb + pos_emb  # (B, T, C)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)  # (B, T, C)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(torch.flatten(logits, 0, 1), torch.flatten(targets), ignore_index=-100)
        return logits, loss

    def generate(self, idx, max_new_tokens=60, eos_id=3):

        with torch.inference_mode():
            done = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
            for _ in range(max_new_tokens):
                if idx.size(1) >= self.max_len:  # out of positions
                    break
                logits, _ = self(idx)  # (B, T, vocab_size)
                next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B, 1) greedy
                next_id[done] = eos_id  # rows that already finished just repeat <EOS>
                idx = torch.cat([idx, next_id], dim=1)  # (B, T + 1)
                new_done = (next_id.squeeze(1) == eos_id)
                done = done | new_done
                if False not in done:
                  break
        return idx

    def count_parameters(self):
        total_params = 0

        for p in self.parameters():
          if p.requires_grad:
            total_params += p.numel()

        return total_params


if __name__ == "__main__":
    torch.manual_seed(42)

    shallow_wide = MiniLLM(n_layer=2, d_model=192, n_head=4)
    deep_narrow = MiniLLM(n_layer=4, d_model=136, n_head=4)

    print(f"        shallow & wide    deep & narrow  ")
    print(f"n_layer:     {2}              {4}")
    print(f"d_model:    {192}            {136}")
    print(f"n_head:      {4}              {4}")
    print(f"parameters: {shallow_wide.count_parameters():,}    {deep_narrow.count_parameters():,}")

    # dummy batch shaped like what dataset.py gives us: (4, 63)

    idx = torch.randint(4, 23, (4, 63))
    targets = torch.randint(4, 23, (4, 63))
    targets[:, :20] = -100  # pretend the command part is masked
    print('\n')

    print(f" Guessing would give a loss of ln(23) = {math.log(23):.3f}")

    for name, model in [("shallow & wide", shallow_wide), ("deep & narrow", deep_narrow)]:
        logits, loss = model(idx, targets)
        print(f"{name}: logits {tuple(logits.shape)}, loss {loss.item():.3f}")

        # greedy generation from a 3 token prompt, just to check the loop runs
        model.eval()
        prompt = torch.tensor([[1, 4, 2]] * 4)  # (4, 3)
        out = model.generate(prompt)
        print(f"{name}: generate {tuple(prompt.shape)} -> {tuple(out.shape)}")
