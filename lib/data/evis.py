from __future__ import print_function, division
import os
from torch.utils.data import Dataset
from torchvision import transforms

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import pdb
import torch 
import random


label_map = {
             1:'television', 
             2:'electronic watch',
             3:'laptop', 
             4:'phone', 
             5:'tablet pc',
             6:'Taxi', 
             7:'Car', 
             8:'Truck',
             9:'Van',
             0:'Bus' 
             }


trans = transforms.ToTensor()

def transform_train_():
    """
    Transform for training dataset.
    The input images are augmented by random cropping and random horizontal flipping.
    """
    mean_value = [0.485, 0.456, 0.406]
    std_value = [0.229, 0.224, 0.225]
    resize = 64
    crop_size = 60
    data_transforms = transforms.Compose([
        transforms.Resize(resize),
        transforms.RandomResizedCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean_value, std_value)
    ])
    return data_transforms


def transform_test_():
    """
    Transform for testing dataset.
    """
    mean_value = [0.485, 0.456, 0.406]
    std_value = [0.229, 0.224, 0.225]
    resize = 64
    crop_size = 60
    data_transforms = transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean_value, std_value)
    ])
    return data_transforms


class EVIS_year(Dataset):

    def __init__(self, root_dir, year, transform=None, batch_order='uniform', data_seed=1):
        """
        Evolution Image Search (EVIS) per year Dataset Class.
        return dataset class contains the data samples within a specific year range.
        
        Args:
            root_dir (string): Folder_name of the dataset. e.g: "data/EVIS_40"
            year (int), month(int).
            transform (callable, optional): Optional image transform.
        
        Note:
            'data_split_by_year.csv' should have already been located under each year folder.
            If not, run generate_data_split().
        """
        super(EVIS_year, self).__init__()
        self.root_dir = os.path.join(root_dir, str(year))
        self.transform = transform
        self.year = year
        set_seed(data_seed)
        
        df = pd.read_csv(os.path.join(self.root_dir, 'data_split_by_year.csv'))

        if batch_order == 'by_class':
            random_order = np.random.permutation(df['label'].unique())
            df['label'] = pd.Categorical(df['label'], categories=random_order, ordered=True)
            df = df.sort_values('label')
        elif batch_order == 'uniform':
            df = df.sample(frac=1).reset_index(drop=True)
            
        paths = df['path']
        labels = df['label']
        self._paths = list(paths)
        self._labels = list(labels)
        
    def __len__(self):
        return len(self._paths)

    def __getitem__(self, idx):       
        path = self._paths[idx]
        label = self._labels[idx]
        
        img_path = os.path.join(self.root_dir, path)
        image = Image.open(img_path)
        
        if self.transform:
            image = self.transform(image)
        else:
            image = trans(image)
             
        return image, label


class EVIS_month(Dataset):
    def __init__(self, root_dir, year, month, transform=None):
        """
        Evolution Image Search (EVIS) per month Dataset Class.
        return dataset class contains the data samples within a specific month range.
        
        Input Args:
            root_dir (string): Folder_name of the dataset. e.g: "data/EVIS_40"
            year (int), month(int).
            transform (callable, optional): Optional image transform.
        
        Note:
            'data_split.csv' should have already been located under each month folder.
            If not, run generate_data_split().
        """
        super(EVIS_month, self).__init__()
        self.root_dir = os.path.join(root_dir, str(year), str(month))
        self.transform = transform
        
        self.year = year
        self.month = month
        
        df = pd.read_csv(os.path.join(self.root_dir, 'data_split.csv'))
        paths = df['path']
        labels = df['label']
        self._paths = list(paths)
        self._labels = list(labels)
        
    def __len__(self):
        return len(self._paths)

    def __getitem__(self, idx): 
        path = self._paths[idx]
        label = self._labels[idx]
        
        img_path = os.path.join(self.root_dir, path)
        image = Image.open(img_path)       
            
        if self.transform:
            image = self.transform(image)
        else:
            image = trans(image)
            
        return image, label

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