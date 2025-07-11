import torch
import torch.nn as nn

class Classifier(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Classifier, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim).to(dtype=torch.float32)
    
    def forward(self, x):
        return self.fc(x)