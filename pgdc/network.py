"""PGDC with the YOLOE-v8l image pyramid. Adapted from YOLOE and Ultralytics (AGPL-3.0)."""
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


class Conv(nn.Module):
    def __init__(self, cin, cout, k=1, stride=1, groups=1, act=True, eps=1e-3):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout, eps=eps)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, channels, shortcut):
        super().__init__()
        self.cv1 = Conv(channels, channels, 3)
        self.cv2 = Conv(channels, channels, 3)
        self.shortcut = shortcut

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.shortcut else y


class C2f(nn.Module):
    def __init__(self, cin, cout, repeats=3, shortcut=False):
        super().__init__()
        self.cv1 = Conv(cin, cout)
        self.m = nn.ModuleList(Bottleneck(cout // 2, shortcut) for _ in range(repeats))
        self.cv2 = Conv((repeats + 2) * (cout // 2), cout)

    def forward(self, x):
        out = list(self.cv1(x).chunk(2, 1))
        for layer in self.m:
            out.append(layer(out[-1]))
        return self.cv2(torch.cat(out, 1))


class SPPF(nn.Module):
    def __init__(self):
        super().__init__()
        self.cv1 = Conv(512, 256)
        self.cv2 = Conv(1024, 512)

    def forward(self, x):
        features = [self.cv1(x)]
        for _ in range(3):
            features.append(F.max_pool2d(features[-1], 5, 1, 2))
        return self.cv2(torch.cat(features, 1))


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(Conv(3, 64, 3, 2), Conv(64, 128, 3, 2), C2f(128, 128, 3, True))
        self.p3 = nn.Sequential(Conv(128, 256, 3, 2), C2f(256, 256, 6, True))
        self.p4 = nn.Sequential(Conv(256, 512, 3, 2), C2f(512, 512, 6, True))
        self.p5 = nn.Sequential(Conv(512, 512, 3, 2), C2f(512, 512, 3, True), SPPF())
        self.top4 = C2f(1024, 512)
        self.top3 = C2f(768, 256)
        self.down3 = Conv(256, 256, 3, 2)
        self.bottom4 = C2f(768, 512)
        self.down4 = Conv(512, 512, 3, 2)
        self.bottom5 = C2f(1024, 512)

    def forward(self, image):
        p3 = self.p3(self.stem(image))
        p4 = self.p4(p3)
        p5 = self.p5(p4)
        top = self.top4(torch.cat((F.interpolate(p5, scale_factor=2), p4), 1))
        x3 = self.top3(torch.cat((F.interpolate(top, scale_factor=2), p3), 1))
        x4 = self.bottom4(torch.cat((self.down3(x3), top), 1))
        x5 = self.bottom5(torch.cat((self.down4(x4), p5), 1))
        return x3, x4, x5


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = Conv(256, 512, act=False, eps=1e-5)
        self.pe = Conv(256, 256, 3, groups=256, act=False, eps=1e-5)
        self.proj = Conv(256, 256, act=False, eps=1e-5)

    def forward(self, x):
        q, k, v = self.qkv(x).view(len(x), 4, 128, 2).split((32, 32, 64), 2)
        weights = ((q.transpose(-2, -1) @ k) * 32**-0.5).softmax(-1)
        return self.proj((v @ weights.transpose(-2, -1)).view_as(x) + self.pe(v.reshape_as(x)))


class PSABlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.ffn = nn.Sequential(Conv(256, 512, eps=1e-5), Conv(512, 256, act=False, eps=1e-5))

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.ffn(x)


class CPFM(nn.Module):
    """Fuse the two prompt tokens, retaining the normalized text slot."""
    def __init__(self):
        super().__init__()
        self.cv1 = Conv(512, 512, eps=1e-5)
        self.m = nn.Sequential(PSABlock(), PSABlock())
        self.cv2 = Conv(512, 512, eps=1e-5)

    def forward(self, text, visual):
        tokens = torch.cat((text, visual), 1).transpose(1, 2).unsqueeze(2)
        a, b = self.cv1(tokens).chunk(2, 1)
        fused = self.cv2(torch.cat((a, self.m(b)), 1))
        return F.normalize(fused[:, :, 0, 0], dim=-1).unsqueeze(1)


CHANNELS = (256, 512, 512)


class VisualPrompt(nn.Module):
    """YOLOE spatially aware visual prompt embedding for one union mask."""
    def __init__(self):
        super().__init__()
        self.cv1 = nn.ModuleList(nn.Sequential(Conv(c, 256, 3), Conv(256, 256, 3)) for c in CHANNELS)
        self.cv2 = nn.ModuleList(nn.Sequential(Conv(c, 256)) for c in CHANNELS)
        self.cv3 = nn.Conv2d(768, 512, 1)
        self.cv4 = nn.Conv2d(768, 16, 3, padding=1)
        self.cv5 = nn.Conv2d(1, 16, 3, padding=1)
        self.cv6 = nn.Sequential(Conv(32, 16, 3), nn.Conv2d(16, 16, 3, padding=1))

    def forward(self, features, mask):
        def combine(branch):
            a, b, c = [layer(x) for layer, x in zip(branch, features)]
            return torch.cat((a, F.interpolate(b, scale_factor=2), F.interpolate(c, scale_factor=4)), 1)

        x = self.cv3(combine(self.cv1)).view(len(mask), 16, 32, -1)
        context = self.cv4(combine(self.cv2))
        score = self.cv6(torch.cat((context, self.cv5(mask)), 1))
        score = score * mask + mask.logical_not() * torch.finfo(score.dtype).min
        weights = score.flatten(2).softmax(-1).unsqueeze(2)
        visual = weights @ x.transpose(-1, -2)
        return F.normalize(visual.reshape(len(mask), 1, 512), dim=-1)


class RepRTA(nn.Module):
    def __init__(self):
        super().__init__()
        self.w12 = nn.Linear(512, 2048)
        self.w3 = nn.Linear(1024, 512)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, -1)
        return F.normalize(x + self.w3(F.silu(a) * b), dim=-1)


class PFEM(nn.Module):
    """Prompt-guided residual with shared projections and per-level normalization."""
    def __init__(self):
        super().__init__()
        self.gl = nn.Linear(512, 512)
        self.bias = nn.Parameter(torch.zeros(1))
        self.proj_conv = nn.Conv2d(512, 512, 3, padding=1, bias=False)
        self.proj_norm = nn.ModuleList(nn.BatchNorm2d(512) for _ in CHANNELS)

    def forward(self, x, prompt, level):
        guide = self.gl(prompt).view(len(x), 1, 1, 512)
        score = torch.einsum("bmchw,bnmc->bmhwn", x.unsqueeze(1), guide).squeeze(-1)
        weights = (score / 512**0.5 + self.bias.view(1, 1, 1, 1)).sigmoid()
        return x + self.proj_norm[level](self.proj_conv(x)) * weights


class Contrast(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.BatchNorm2d(512, eps=1e-3)
        self.logit_scale = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x, prompt):
        sim = torch.einsum("bchw,bkc->bkhw", self.norm(x), prompt)
        return sim * self.logit_scale.exp() + self.bias


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cv2 = nn.ModuleList(nn.Sequential(Conv(c, 64, 3), Conv(64, 64, 3), nn.Conv2d(64, 64, 1))
                                 for c in CHANNELS)
        self.cv3 = nn.ModuleList(nn.Sequential(Conv(c, 256, 3), Conv(256, 256, 3), nn.Conv2d(256, 512, 1))
                                 for c in CHANNELS)
        self.cv4 = nn.ModuleList(Contrast() for _ in CHANNELS)
        self.dfl = nn.Sequential()
        self.dfl.add_module("conv", nn.Conv2d(16, 1, 1, bias=False))
        self.reprta = RepRTA()
        self.savpe = VisualPrompt()
        self.prompt_feature_attention = nn.ModuleList([PFEM(), PFEM()])

    def forward(self, features, prompt):
        levels, anchors, strides = [], [], []
        for i, (x, stride) in enumerate(zip(features, (8, 16, 32))):
            cls = self.cv3[i](x)
            for block in self.prompt_feature_attention:
                cls = block(cls, prompt, i)
            logits = self.cv4[i](cls, prompt)
            levels.append(torch.cat((self.cv2[i](x), logits), 1).flatten(2))
            h, w = x.shape[-2:]
            y, u = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype) + .5,
                                  torch.arange(w, device=x.device, dtype=x.dtype) + .5, indexing="ij")
            anchors.append(torch.stack((u, y), -1).view(-1, 2))
            strides.append(x.new_full((h * w,), stride))

        dist, logits = torch.cat(levels, 2).split((64, 1), 1)
        prob = dist.view(len(x), 4, 16, -1).transpose(2, 1).softmax(1)
        left, right = self.dfl(prob).view(len(x), 4, -1).chunk(2, 1)
        centers = torch.cat(anchors).T.unsqueeze(0)
        lo, hi = centers - left, centers + right
        boxes = torch.cat(((lo + hi) / 2, hi - lo), 1) * torch.cat(strides)
        return torch.cat((boxes, logits.sigmoid()), 1)


class PGDC(nn.Module):
    """One forward pass per prompt. Inputs are RGB images and one text vector per image."""
    def __init__(self, weights):
        super().__init__()
        self.pyramid = Pyramid()
        self.head = Head()
        self.prompt_fusion = CPFM()
        state = load_file(str(weights / "pyramid.safetensors"))
        state.update(load_file(str(weights / "head.safetensors")))
        self.load_state_dict(state)
        self.eval()

    @torch.inference_mode()
    def forward(self, images, text, masks=None):
        features = self.pyramid(images)
        prompt = self.head.reprta(text)
        if masks is not None:
            prompt = self.prompt_fusion(prompt, self.head.savpe(features, masks))
        return self.head(features, prompt)
