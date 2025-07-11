import torch 
import numpy as np
import pdb 
import os
import pandas as pd
from PIL import Image

from torchvision.transforms.functional import rotate
from torch.utils.data import Dataset
from torchvision import datasets, transforms

def rotate_images(X, y, angle, N, sample_range):
    # Check if X or y are JAX arrays and convert them to NumPy arrays first
    if 'jax' in str(type(X)):
        X = np.array(X)
    if 'jax' in str(type(y)):
        y = np.array(y)

    # Then, ensure X and y are PyTorch tensors
    if not isinstance(X, torch.Tensor):
        X = torch.tensor(X, dtype=torch.float)  # Specify dtype as needed
    if not isinstance(y, torch.Tensor):
        y = torch.tensor(y, dtype=torch.long)

    # X shape is assumed to be [num_samples, channels, height, width]
    # y is [num_samples]
    num_samples, height, width = X.shape
    device = X.device  # Keeps operations on the same device as X

    # Prepare output tensors
    rotated_images = torch.zeros((N, 1, height, width), device=device)
    rotated_labels = torch.zeros((N), dtype=torch.long, device=device)
    rotation_angle = torch.zeros((N), device=device)

    # Sample N random indices without replacement
    torch.manual_seed(0)
    indices = torch.randperm(num_samples)[:N].to(device)
    sampled_images = X[indices]
    sampled_labels = y[indices]

    #epsilon = torch.rand(1, device=device).item()  # Noise term
    #rotated_angle = angle + 2 * sample_range * epsilon - sample_range

    rotated_images = rotate(sampled_images.float(), angle, fill=0).squeeze(1).numpy()
    
    return rotated_images, sampled_labels


class RotatedMNIST(Dataset):
    def __init__(self, root, train=False, transform=None, angle=45, N=500, sample_range=3.6):
        self.mnist = datasets.MNIST(root=root, train=train, download=True, transform=transform)
        self.angle = angle
        self.N = N
        self.sample_range = sample_range
        self.transform = transform
        self.rotated_images, self.rotated_labels = self.preprocess(self.mnist.data, self.mnist.targets)

    def preprocess(self, X, y):
        return rotate_images(X, y, self.angle, self.N, self.sample_range)

    def __len__(self):
        return len(self.rotated_images)

    def __getitem__(self, idx):
        img = self.rotated_images[idx]
        label = self.rotated_labels[idx]
        if self.transform:
            img = self.transform(img)
        return img, label