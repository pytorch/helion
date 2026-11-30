import torch
torch.manual_seed(0)
def base(logits, bias):
    s = torch.sigmoid(logits); b = (s + bias).view(torch.int32); v = torch.where(b < 0, -2147483648 - b, b)
    idx = torch.arange(256, dtype=torch.int32); ids = []
    for _ in range(8):
        best = v.amax(); bid = torch.where(v == best, idx, 256).amin(); v = torch.where(idx == bid, -2147483648, v); ids.append(int(bid))
    return ids
def halves(L, bias):  # L [R,256]
    s = torch.sigmoid(L).view(-1, 2, 128).permute(1, 0, 2); bb = bias.view(2, 1, 128)
    b = (s + bb).view(torch.int32); v = torch.where(b < 0, -2147483648 - b, b)
    idx = torch.arange(256, dtype=torch.int32).view(2, 1, 128); out = []
    for _ in range(8):
        best = v.amax(2).amax(0); bid = torch.where(v == best[None, :, None], idx, 256).amin(2).amin(0)
        v = torch.where(idx == bid[None, :, None], -2147483648, v); out.append(bid)
    return torch.stack(out, 1)
bad = 0
for t in range(3000):
    L = torch.randn(8, 256)
    if t % 2: L = (L * 4).round() / 4  # ties
    bias = torch.randn(256) * 0.01 if t % 3 else torch.zeros(256)
    h = halves(L, bias)
    for r in range(8): bad += h[r].tolist() != base(L[r], bias)
print("mismatches", bad, "of", 3000 * 8)
