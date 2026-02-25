import torch.nn as nn

class LastLayer(nn.Module):
    def __init__(self, in_features=512, out_features=2):
        super().__init__()
        self.out_features = out_features
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.fc(x)