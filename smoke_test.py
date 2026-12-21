from pathlib import Path
import torch
import yaml
from models.resnet1d import ResNet1D

cfg = yaml.safe_load(Path(__file__).with_name("configs").joinpath("baseline.yaml").read_text())
assert cfg["labels"] == ["NORM", "MI", "STTC", "CD", "HYP"]
torch.manual_seed(cfg["seed"])
torch.set_num_threads(2)
model = ResNet1D(cfg["dropout"])
opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
x = torch.randn(4, 12, 1000)
y = torch.randint(2, (4, 5)).float()
before = model.head[-1].weight.detach().clone()
z = model(x)
assert z.shape == y.shape
loss = torch.nn.BCEWithLogitsLoss()(z, y)
loss.backward()
assert all(torch.isfinite(p.grad).all() for p in model.parameters())
opt.step()
assert not torch.equal(before, model.head[-1].weight)
model.eval()
with torch.no_grad():
    probs = model(x[:1]).sigmoid()
    assert probs.shape == (1, 5) and ((probs >= 0) & (probs <= 1)).all()
print("PASS", torch.__version__, "CUDA available", torch.cuda.is_available(),
      "parameters", sum(p.numel() for p in model.parameters()))
