"""ohs_models_v1.py - one small U-Net used for both stages: masked-reconstruction pretraining (out_ch = 32 bands) and segmentation fine-tuning
(out_ch = 24 classes). Fine-tuning loads every weight except the final 1x1 'head'."""
import torch, torch.nn as nn, torch.nn.functional as F

def cbr(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class Block(nn.Module):
    def __init__(self, i, o): super().__init__(); self.f = nn.Sequential(cbr(i, o), cbr(o, o))
    def forward(self, x): return self.f(x)

class UNet(nn.Module):
    def __init__(self, in_ch=32, out_ch=32, base=64, depth=4):
        super().__init__(); ch = [base * 2 ** i for i in range(depth)]; self.enc = nn.ModuleList(); c = in_ch
        for o in ch: self.enc.append(Block(c, o)); c = o
        self.up = nn.ModuleList(); self.dec = nn.ModuleList()
        for i in range(depth - 1, 0, -1):
            self.up.append(nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2)); self.dec.append(Block(ch[i - 1] * 2, ch[i - 1]))
        self.head = nn.Conv2d(ch[0], out_ch, 1)
    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x)
            if i < len(self.enc) - 1: skips.append(x); x = F.max_pool2d(x, 2)
        for up, dec in zip(self.up, self.dec): x = up(x); x = dec(torch.cat([x, skips.pop()], 1))
        return self.head(x)

def load_pretrained(model, path):
    sd = torch.load(path, map_location='cpu')['model']; sd = {k: v for k, v in sd.items() if not k.startswith('head.')}
    missing, unexpected = model.load_state_dict(sd, strict=False); return missing, unexpected
