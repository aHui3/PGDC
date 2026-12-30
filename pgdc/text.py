"""Text-only MobileCLIP-B(LT) inference. Adapted from Apple ML-MobileCLIP (MIT)."""
import torch
from torch import nn
from torch.nn import functional as F


class EncoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(512)
        self.qkv = nn.Linear(512, 1536)
        self.proj = nn.Linear(512, 512)
        self.ln2 = nn.LayerNorm(512)
        self.fc1 = nn.Linear(512, 2048)
        self.fc2 = nn.Linear(2048, 512)

    def forward(self, x, mask):
        b, n, _ = x.shape
        qkv = self.qkv(self.ln1(x)).view(b, n, 3, 8, 64).transpose(1, 3).contiguous()
        q, k, v = qkv.unbind(2)
        weights = ((q * 0.125) @ k.transpose(-1, -2) + mask).softmax(-1)
        x = x + self.proj((weights @ v).transpose(1, 2).reshape(b, n, 512))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class TextEncoder(nn.Module):
    def __init__(self, weights):
        super().__init__()
        import open_clip

        self.tokenize = open_clip.get_tokenizer("ViT-B-16")
        self.embedding_layer = nn.Embedding(49408, 512)
        self.position = nn.Parameter(torch.empty(1, 77, 512))
        self.transformer = nn.ModuleList(EncoderBlock() for _ in range(12))
        self.final_layer_norm = nn.LayerNorm(512)
        self.projection_layer = nn.Parameter(torch.empty(512, 512))
        # Apple distributes both towers in one checkpoint. Use only the text tower.
        source = torch.load(weights, map_location="cpu", weights_only=True)
        blocks = {
            "pre_norm_mha.0": "ln1", "pre_norm_mha.1.qkv_proj": "qkv",
            "pre_norm_mha.1.out_proj": "proj", "pre_norm_ffn.0": "ln2",
            "pre_norm_ffn.1": "fc1", "pre_norm_ffn.4": "fc2",
        }
        state = {}
        for key, value in source.items():
            if not key.startswith("text_encoder."):
                continue
            key = key[len("text_encoder."):]
            if key.startswith("positional_embedding."):
                key, value = "position", value.reshape(1, 77, 512)
            for original, local in blocks.items():
                key = key.replace(original, local)
            state[key] = value
        self.load_state_dict(state)
        self.eval()

    @torch.inference_mode()
    def forward(self, queries):
        tokens = self.tokenize(queries).to(self.position.device)
        x = self.embedding_layer(tokens) + self.position
        mask = x.new_full((77, 77), float("-inf")).triu_(1)
        for layer in self.transformer:
            x = layer(x, mask)
        end = self.final_layer_norm(x)[torch.arange(len(x), device=x.device), tokens.argmax(-1)]
        return F.normalize(end @ self.projection_layer, dim=-1)


class Queries:
    """Encode each distinct phrase once per run, including the FSC-147 vocabulary."""
    def __init__(self, weights, device):
        self.encoder = TextEncoder(weights).to(device)
        self.bank = {}

    def __call__(self, phrases):
        missing = list(dict.fromkeys(q for q in phrases if q not in self.bank))
        if missing:
            self.bank.update(zip(missing, self.encoder(missing)))
        return torch.stack([self.bank[q] for q in phrases]).unsqueeze(1)
