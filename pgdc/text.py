"""Text-only MobileCLIP-B(LT) inference. Adapted from Apple ML-MobileCLIP (MIT)."""
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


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
        state = {}
        for i in range(3):
            state.update(load_file(str(weights / f"text-{i}.safetensors")))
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
    """Use the exact FSC-147 vectors when available, encoding new phrases on demand."""
    def __init__(self, weights):
        self.weights = weights
        self.bank = load_file(str(weights / "fsc147.safetensors"))
        self.encoder = None

    def __call__(self, phrases):
        missing = sorted(set(phrases).difference(self.bank))
        if missing:
            if self.encoder is None:
                self.encoder = TextEncoder(self.weights)
            self.bank.update(zip(missing, self.encoder(missing)))
        return torch.stack([self.bank[q] for q in phrases]).unsqueeze(1)
