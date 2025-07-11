import torch
import torch.nn as nn


class TransformerFeatureExtractor(nn.Module):
    def __init__(self, model):
        super(TransformerFeatureExtractor, self).__init__()
        self.model = model

    def forward(self, x):
        return self.model.get_cls_embed(x)
