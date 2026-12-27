from torch import nn


def conv_bn(cin, cout, kernel, stride=1):
    return nn.Sequential(
        nn.Conv1d(cin, cout, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm1d(cout),
    )


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.path = nn.Sequential(
            conv_bn(cin, cout, 3, stride), nn.ReLU(), conv_bn(cout, cout, 3)
        )
        self.skip = (nn.Identity() if cin == cout and stride == 1
                     else conv_bn(cin, cout, 1, stride))

    def forward(self, x):
        return (self.path(x) + self.skip(x)).relu()


class ResNet1D(nn.Module):
    """Return raw logits in NORM, MI, STTC, CD, HYP order."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(12, 64, 7, 2), nn.ReLU(),
                                  nn.MaxPool1d(3, 2, 1))
        blocks = []
        cin = 64
        for width in (64, 128, 256, 512):
            blocks.extend([Block(cin, width, 1 if cin == width else 2),
                           Block(width, width)])
            cin = width
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(512, 5))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (12, 1000):
            raise ValueError("Expected ECG [batch, 12, 1000]")
        return self.head(self.blocks(self.stem(x)))
