import pathlib
import tarfile
import requests
import shutil
import pdb
import numpy as np

from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
import torch
import os
import random

URLS = {"matched-frequency" : "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz",
        "threshold-0.7" : "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-threshold0.7.tar.gz",
        "top-images": "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-top-images.tar.gz",
        "val": "https://imagenet2val.s3.amazonaws.com/imagenet_validation.tar.gz"}

FNAMES = {"matched-frequency" : "imagenetv2-matched-frequency-format-val",
        "threshold-0.7" : "imagenetv2-threshold0.7-format-val",
        "top-images": "imagenetv2-top-images-format-val",
        "val": "imagenet_validation"}

#normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

te_transforms = transforms.Compose([
                                    transforms.Resize(256),
									transforms.CenterCrop(224),
									transforms.ToTensor(),
									#normalize
                                    ])

class ImageNetV2(Dataset):
    def __init__(self, variant="matched-frequency", batch_order='uniform', data_seed=0, transform=te_transforms, location="."):
        self.dataset_root = pathlib.Path(f"{location}/imagenetv2-{variant}-format-val/")
        self.fnames = list(self.dataset_root.glob("**/*.jpeg"))
        self.transform = transform
        assert variant in URLS, f"unknown V2 Variant: {variant}"
        set_seed(data_seed)
        print(f'Setting data seed to {data_seed}')

        #pdb.set_trace()

        if batch_order == 'by_class':
            self.fnames = sort_by_class(self.fnames)
        elif batch_order == 'uniform':
            self.fnames = np.random.permutation(self.fnames)

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, i):
        #pdb.set_trace()

        img, label = Image.open(self.fnames[i]), int(self.fnames[i].parent.name)
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def sort_by_class(fnames):
    class_numbers = [int(path.parts[-2]) for path in fnames]  # The second last part is the class number

    # Step 2: Generate a random permutation of class numbers
    unique_classes = np.unique(class_numbers)
    random_permutation = np.random.permutation(unique_classes)

    # Create a mapping from original classes to their randomly permuted order
    class_map = {cls: i for i, cls in enumerate(random_permutation)}

    # Step 3: Reorder the paths based on the permuted class order
    sorted_indices = np.argsort([class_map[class_num] for class_num in class_numbers])
    paths_sorted = [fnames[i] for i in sorted_indices]
    return paths_sorted

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False