import torch.nn as nn


class DemoModel(nn.Module):
    def __init__(self, layer_num=1, num_classes=10):
        super().__init__()

        layers = []
        for _ in range(layer_num - 1):
            layers.extend([nn.Linear(10, 10), nn.ReLU()])
        self.feature = nn.Sequential(*layers)

        self.head = nn.Linear(10, num_classes)

    def forward(self, x):
        y = self.feature(x)
        y = y.sum(dim=1)
        return self.head(y)
