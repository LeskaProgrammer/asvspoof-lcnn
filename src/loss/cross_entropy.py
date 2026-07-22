import torch
from torch import nn


class CrossEntropyLoss(nn.Module):
    def __init__(self, class_weights=None):
        super().__init__()
        weight = None
        if class_weights is not None:
            weight = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", weight)
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)

    def forward(self, logits, labels, **batch):
        return {"loss": self.criterion(logits, labels)}
