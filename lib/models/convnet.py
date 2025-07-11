import torch
import torch.nn as nn 

class ConvNet(nn.Module):
    def __init__(self, num_input_channels, num_classes):
        super(ConvNet, self).__init__()
        self.enc = nn.Sequential(self.conv_block(num_input_channels, 32), self.conv_block(32, 32),
                                 self.conv_block(32, 32), self.conv_block(32, 32))
        self.classifier = nn.Linear(32, num_classes, bias=True)


    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        x = self.enc(x)
        x = torch.mean(x, dim=(2, 3))
        logits = self.classifier(x)
        return logits