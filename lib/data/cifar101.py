
import torch
from torch.utils.data import Dataset
import numpy as np
import os
import pdb
import random

class CIFAR101(Dataset):
    def __init__(self, root_dir, batch_order, transform=None, data_seed=0):
        imgs = np.load(os.path.join(root_dir, 'CIFAR-10.1/cifar10.1_v6_data.npy'))  # Load images
        labels = np.load(os.path.join(root_dir, 'CIFAR-10.1/cifar10.1_v6_labels.npy'))  # Load labels
        #pdb.set_trace()
        set_seed(data_seed)
        print(f'Setting data seed to {data_seed}')
        

        if batch_order == 'by_class':
            labels, imgs = sort_by_class(labels, imgs)
            shuffle = False
        
        elif batch_order == 'uniform':
            rand_idx = np.random.permutation(np.arange(len(imgs)))
            imgs, labels = imgs[rand_idx], labels[rand_idx]
        
        imgs = np.transpose(imgs, (0, 3, 1, 2))
        self.imgs = imgs.astype(np.float32) / 255
        self.labels = labels
        self.transform = transform  # Optional transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.imgs[idx]
        label = self.labels[idx]

        # Convert image to tensor and apply any transformations
        if self.transform:
            image = self.transform(image)

        return torch.tensor(image, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

def sort_by_class(labels, imgs):
    unique_classes = np.unique(labels)
    random_order = np.random.permutation(unique_classes)

    # 2. Create a mapping for the random order
    class_map = {cls: i for i, cls in enumerate(random_order)}

    # 3. Sort labels according to the shuffled class order
    sorted_indices = np.argsort([class_map[label] for label in labels])

    # 4. Reorder images and labels based on the new sorted order
    imgs = imgs[sorted_indices]
    labels = labels[sorted_indices]
    return labels, imgs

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