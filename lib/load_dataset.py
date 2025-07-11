import os
import argparse
import json
from argparse import Namespace
from typing import Callable, Dict, Optional, Sequence, Set, Tuple, Union
from PIL import Image

import pdb
import numpy as np
import random
import torch
from pathlib import Path
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset, Subset
from torchvision.datasets import CIFAR10

from robustbench.data import load_cifar10c, load_cifar100c, load_cifar10, load_imagenetc, load_imagenet
from wildtime.data.huffpost import HuffPost
from wildtime.data.yearbook import Yearbook
from wildtime.data.arxiv import ArXiv
from wildtime.data.fmow import FMoW
from wildtime.data.mimic import MIMIC

from lib.data.mnist import RotatedMNIST
from lib.data.evis import EVIS_year, transform_test_
from lib.data.cifar101 import CIFAR101
from lib.data.imagenetv2 import ImageNetV2

# import lib.data.domainbed

import itertools


def load_dataset(
    dataset_name: str,
    corruptions: str,
    n_examples: int,
    batch_size: int,
    severity: int = 5,
    data_dir: str = "./data",
    batch_order: bool = "uniform",
    subsample_p: float = None,
    data_seed: int = 0,
    mode: int = 2,
    calib_seed: int = 0,
    n_examples_calib: int = 1000,
    # label_shift: bool = False,
) -> DataLoader:

    assert batch_order in ["uniform", "by_class"], f"unknown batch_order argument: {batch_order}"

    collate_fn = None
    shuffle = True if batch_order == "uniform" else False
    # label_shift = True if batch_order == 'by_class' else False

    # load source data
    if severity == 0:
        x_test, y_test = load_indistribution_test_dataset(
            dataset_name, n_examples, n_examples_calib, data_dir, calib_seed, data_seed
        )
        dataset = TensorDataset(x_test, y_test)

    else:
        if dataset_name == "cifar10":
            x_test, y_test = load_cifar10c(n_examples, severity, data_dir, [corruptions], batch_order)
            dataset = TensorDataset(x_test, y_test)

        elif dataset_name == "cifar100":
            x_test, y_test = load_cifar100c(n_examples, severity, data_dir, [corruptions], batch_order)
            dataset = TensorDataset(x_test, y_test)
            # pdb.set_trace()

        elif dataset_name == "yearbook":
            dataset = load_yearbook(
                data_dir, corruptions, mode=mode, subsample_p=subsample_p, batch_order=batch_order, data_seed=data_seed
            )

        elif dataset_name == "huffpost":
            dataset = load_huffpost(data_dir, corruptions, mode=mode)

        elif dataset_name == "arxiv":
            dataset = load_arxiv(data_dir, corruptions, mode=mode)
        # changed mode to 1!!
        elif dataset_name == "fmow":
            dataset = load_fmow(
                data_dir, corruptions, mode=1, subsample_p=subsample_p, batch_order=batch_order, data_seed=data_seed
            )

        elif dataset_name == "fmow_features":
            dataset = load_fmow_clip_features(data_dir, corruptions, mode=2)

        elif dataset_name == "mimic_mortality":
            dataset = load_mimic_mortality(data_dir, corruptions, mode=2)
            collate_fn = collate_fn_mimic

        elif dataset_name == "mimic_readmission":
            dataset = load_mimic_readmission(data_dir, corruptions, mode=2)
            collate_fn = collate_fn_mimic

        elif dataset_name == "mnist":
            dataset = load_mnist(data_dir, corruptions, n_examples, mode=2)

        elif dataset_name == "mnist_features":
            dataset = load_mnist_clip_features(data_dir, corruptions, mode=2)

        elif dataset_name == "evis":
            dataset = load_evis(data_dir, corruptions, batch_order, data_seed)

        elif dataset_name == "cifar101":
            dataset = load_cifar101(data_dir, batch_order, data_seed)

        elif dataset_name == "imagenetv2":
            dataset = load_imagenetv2(data_dir, batch_order, data_seed)

        elif dataset_name == "imagenetc":
            x_test, y_test = load_imagenetc(
                n_examples, severity, data_dir, False, [corruptions], batch_order=batch_order
            )
            dataset = TensorDataset(x_test, y_test)

        elif dataset_name == "pacs":
            dataset = load_pacs(data_dir, corruptions)

        elif dataset_name == "vlcs":
            dataset = load_vlcs(data_dir, corruptions)

        else:
            raise ValueError("dataset name unknown {}".format(dataset_name))

    # pdb.set_trace()
    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    print("Test dataset object ID:", id(dataloader.dataset))

    return dataloader


def load_source_dataset(
    dataset_name: str,
    data_dir: str = "./data",
) -> Tuple[torch.Tensor, torch.Tensor]:

    # Load a *fresh*, isolated dataset for calibration
    if dataset_name == "cifar10":
        x_test, y_test = load_cifar10_like_c(n_examples=10000, data_dir=data_dir)

    elif dataset_name == "yearbook":
        x_test, y_test = load_yearbook_source_data(data_dir=data_dir)

    elif dataset_name == "fmow":
        x_test, y_test = load_fmow_source_data(data_dir=data_dir, mode=1)

    elif dataset_name == "imagenetc" or dataset_name == "imagenetv2":
        x_test, y_test = load_imagenet(n_examples=50000, data_dir=data_dir)

    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    return x_test, y_test


# dont use a dataloader as this will interfer with the testloader and results are no more deterministic !!
def load_calibration_dataset(
    dataset_name: str,
    n_examples: int,
    data_dir: str = "./data",
    calib_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:

    x_source, y_source = load_source_dataset(dataset_name, data_dir)

    # Subsample calibration set deterministically
    rng = np.random.default_rng(seed=calib_seed)
    indices = rng.choice(len(x_source), size=n_examples, replace=False)

    x_calib = x_source[indices]
    y_calib = y_source[indices]

    return x_calib, y_calib


def load_indistribution_test_dataset(
    dataset_name: str,
    n_examples: int,
    n_examples_calib: int,
    data_dir: str = "./data",
    calib_seed: int = 0,
    data_seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:

    x_source, y_source = load_source_dataset(dataset_name, data_dir)

    # Subsample calibration set deterministically
    rng = np.random.default_rng(seed=calib_seed)
    indices = rng.choice(len(x_source), size=n_examples_calib, replace=False)

    # ensure test data set and calibration set are disjoint
    mask = np.ones(len(x_source), dtype=bool)
    mask[indices] = False
    remaining_indices = np.where(mask)[0]

    # Subsample desired number of examples from remaining data
    rng = np.random.default_rng(seed=data_seed)
    subsample_size = min(n_examples, len(remaining_indices))
    subsample_indices = rng.choice(remaining_indices, size=subsample_size, replace=False)

    x_test = x_source[subsample_indices]
    y_test = y_source[subsample_indices]

    return x_test, y_test


def load_yearbook_source_data(data_dir, corruption_list=None, mode=2):
    if corruption_list is None:
        corruption_list = list(range(1930, 1970))  # 1930–1969
    all_images = []
    all_labels = []

    for corruption in corruption_list:
        dataset = load_yearbook(data_dir, corruption, mode=mode)
        images = dataset.datasets[corruption][mode]["images"]
        labels = dataset.datasets[corruption][mode]["labels"]

        all_images.append(images)
        all_labels.append(labels)

    # Concatenate across corruptions
    all_images = np.concatenate(all_images, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    # pdb.set_trace()
    image_tensor = torch.FloatTensor(all_images).permute(0, 3, 1, 2)
    label_tensor = torch.from_numpy(all_labels).long()

    return image_tensor, label_tensor


def load_fmow_source_data(data_dir, corruption_list=None, mode=2):
    if corruption_list is None:
        corruption_list = list(range(0, 13))  # offline_time=13

    all_image_tensors = []
    all_labels = []

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )

    for corruption in corruption_list:
        dataset = load_fmow(data_dir, corruption, mode=mode)
        idxs = dataset.datasets[corruption][mode]["image_idxs"]
        labels = dataset.datasets[corruption][mode]["labels"]

        for idx in idxs:
            img_path = os.path.join(data_dir, "fmow_v1.1", "images", f"rgb_img_{idx}.png")
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img)  # (3, H, W)
            all_image_tensors.append(img_tensor)

        all_labels.append(labels)

    # Stack image tensors: (N, 3, H, W)
    image_tensor = torch.stack(all_image_tensors, dim=0)

    # Concatenate all label arrays/lists
    all_labels = np.concatenate(all_labels, axis=0)
    label_tensor = torch.from_numpy(all_labels).long()

    return image_tensor, label_tensor


def load_cifar10_like_c(data_dir: str = "./data", n_examples: Optional[int] = None):
    dataset = CIFAR10(root=data_dir, train=False, download=True)
    x_list, y_list = [], []

    for i in range(len(dataset)):
        img, label = dataset[i]  # img is PIL
        img = np.array(img)  # convert to ndarray (HWC)
        img = img.transpose(2, 0, 1)  # HWC → CHW
        img = torch.tensor(img).float() / 255.0  # to float32 tensor
        x_list.append(img)
        y_list.append(label)

        if n_examples is not None and len(x_list) >= n_examples:
            break

    x_tensor = torch.stack(x_list)
    y_tensor = torch.tensor(y_list)

    return x_tensor, y_tensor


def load_source_dataset_old(
    dataset_name: str, batch_size: int, data_dir: str = "./data", shuffle: bool = False, n_examples: int = None
) -> Tuple[torch.Tensor, torch.Tensor]:

    if dataset_name == "cifar10":
        x_test, y_test = load_cifar10(n_examples=n_examples, data_dir=data_dir)
        dataset = TensorDataset(x_test, y_test)

    elif dataset_name == "yearbook":
        datasets = []
        for timestep in range(1930, 1970):
            datasets.append(load_yearbook(data_dir, timestep, mode=0))
        dataset = ConcatDataset(datasets)

    elif dataset_name == "fmow":
        datasets = []
        for timestep in range(0, 11):
            datasets.append(load_fmow(data_dir, timestep, mode=0))
        dataset = ConcatDataset(datasets)

    else:
        raise ValueError("dataset name unknown {}".format(dataset_name))

    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)

    return dataloader


def load_huffpost(data_dir, corruption, mode=2):
    # not strictly ordered by classes but not shuffled either
    wildtime_conf = {
        "method": "erm",
        "random_seed": 1,
        "mini_batch_size": 100,
        "reduced_train_prop": None,
        "data_dir": data_dir,
        "difficulty": False,
    }

    wildtime_conf = argparse.Namespace(**wildtime_conf)

    dataset = HuffPost(wildtime_conf)
    dataset.mode = mode
    dataset.current_time = corruption
    # pdb.set_trace()

    return dataset


def load_arxiv(data_dir, corruption, mode=2):

    wildtime_conf = {
        "method": "erm",
        "random_seed": 1,
        "mini_batch_size": 100,
        "reduced_train_prop": None,
        "data_dir": data_dir,
        "difficulty": False,
    }

    wildtime_conf = argparse.Namespace(**wildtime_conf)

    dataset = ArXiv(wildtime_conf)
    dataset.mode = mode
    dataset.current_time = corruption

    return dataset


def load_yearbook(data_dir, corruption, mode=2, subsample_p=None, N=32, batch_order="uniform", data_seed=0):

    wildtime_conf = {
        "method": "erm",
        "random_seed": 1,
        "mini_batch_size": 100,
        "reduced_train_prop": None,
        "data_dir": data_dir,
        "difficulty": False,
    }

    wildtime_conf = argparse.Namespace(**wildtime_conf)

    dataset = Yearbook(wildtime_conf)
    dataset.mode = mode
    dataset.current_time = corruption

    if subsample_p is not None:
        subsampled_inputs, subsampled_labels = subsample_data(
            inputs=dataset.datasets[corruption][mode]["images"],
            labels=dataset.datasets[corruption][mode]["labels"],
            N=N,
            p=subsample_p,
        )
        dataset.datasets[corruption][mode]["images"] = subsampled_inputs
        dataset.datasets[corruption][mode]["labels"] = subsampled_labels

    # pdb.set_trace()
    # print(f'len: {len(dataset)}, class 1: {dataset.datasets[corruption][mode]["labels"].sum()}, class 0: {len(dataset) - dataset.datasets[corruption][mode]["labels"].sum()}')
    return dataset


def load_fmow(data_dir, corruption, mode=2, subsample_p=None, N=100, batch_order="uniform", data_seed=0):

    wildtime_conf = {
        "method": "erm",
        "random_seed": 1,
        "mini_batch_size": 100,
        "reduced_train_prop": None,
        "data_dir": data_dir,
        "difficulty": False,
    }

    wildtime_conf = argparse.Namespace(**wildtime_conf)

    dataset = FMoW(wildtime_conf)
    dataset.mode = mode
    dataset.current_time = corruption

    if subsample_p is not None:
        subsampled_inputs, subsampled_labels = subsample_data(
            inputs=dataset.datasets[corruption][mode]["image_idxs"],
            labels=dataset.datasets[corruption][mode]["labels"],
            N=N,
            p=subsample_p,
        )
        dataset.datasets[corruption][mode]["image_idxs"] = subsampled_inputs
        dataset.datasets[corruption][mode]["labels"] = subsampled_labels

    return dataset


def load_fmow_clip_features(data_dir, corruption, mode=2):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    features_path = f"../../../../nvmestore/mschirm/clip/fmow/{corruption}"
    features = torch.load(f"{features_path}/image_features.pt", map_location=device)
    labels = torch.load(f"{features_path}/labels.pt", map_location=device)

    dataset = TensorDataset(features.to(dtype=torch.float32), labels)

    return dataset


def load_mimic_mortality(data_dir, corruption, mode=2):

    wildtime_conf = {
        "method": "erm",
        "random_seed": 1,
        "mini_batch_size": 128,
        "reduced_train_prop": None,
        "data_dir": data_dir,
        "difficulty": False,
        "prediction_type": "mortality",
    }

    wildtime_conf = argparse.Namespace(**wildtime_conf)

    dataset = MIMIC(wildtime_conf)
    dataset.mode = mode
    dataset.current_time = corruption

    return dataset


def load_mimic_readmission(data_dir, corruption, mode=2):

    wildtime_conf = {
        "method": "erm",
        "random_seed": 1,
        "mini_batch_size": 128,
        "reduced_train_prop": None,
        "data_dir": data_dir,
        "difficulty": False,
        "prediction_type": "readmission",
    }

    wildtime_conf = argparse.Namespace(**wildtime_conf)

    dataset = MIMIC(wildtime_conf)
    dataset.mode = mode
    dataset.current_time = corruption

    return dataset


def load_mnist(data_dir, corruption, n_examples, mode=2, sample_range=3.6):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

    dataset = RotatedMNIST(
        data_dir, train=mode == 0, transform=transform, angle=corruption, N=n_examples, sample_range=sample_range
    )

    return dataset


def load_mnist_clip_features(data_dir, corruption, mode=2):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    features_path = f"../../../../nvmestore/mschirm/clip/mnist/{corruption}"
    features = torch.load(f"{features_path}/image_features.pt", map_location=device)
    labels = torch.load(f"{features_path}/labels.pt", map_location=device)

    dataset = TensorDataset(features.to(dtype=torch.float32), labels)

    return dataset


def load_evis(data_dir, corruption, batch_order, data_seed):
    dataset = EVIS_year(
        root_dir=data_dir, year=corruption, transform=transform_test_(), batch_order=batch_order, data_seed=data_seed
    )

    return dataset


def load_cifar101(data_dir, batch_order, data_seed):
    dataset = CIFAR101(root_dir=data_dir, batch_order=batch_order, transform=None, data_seed=data_seed)

    return dataset


def load_imagenetv2(data_dir, batch_order, data_seed):
    # ordered by class by default !
    dataset = ImageNetV2(location=data_dir, batch_order=batch_order, data_seed=data_seed)

    return dataset


def collate_fn_mimic(batch):
    codes = [item[0][0] for item in batch]
    types = [item[0][1] for item in batch]
    target = torch.Tensor([item[1] for item in batch])
    if len(batch[0]) == 2:
        return [(codes, types), target]
    else:
        groupid = torch.cat([item[2] for item in batch], dim=0).unsqueeze(1)
        return [(codes, types), target, groupid]


def subsample_data(inputs, labels, N, p):
    # Ensure inputs and labels are numpy arrays
    inputs = np.array(inputs)
    labels = np.array(labels)

    # Separate the indices of the two classes
    class_0_indices = np.where(labels == 0)[0]
    class_1_indices = np.where(labels == 1)[0]

    # Calculate the number of samples for each class
    n_class_1 = int(N * p)
    n_class_0 = N - n_class_1

    # Subsample the indices
    selected_class_1_indices = np.random.choice(class_1_indices, n_class_1, replace=False)
    selected_class_0_indices = np.random.choice(class_0_indices, n_class_0, replace=False)

    # Combine the indices
    selected_indices = np.concatenate([selected_class_1_indices, selected_class_0_indices])

    # Subsample the inputs and labels
    subsampled_inputs = inputs[selected_indices]
    subsampled_labels = labels[selected_indices]

    return subsampled_inputs, subsampled_labels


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


def select_image_folder(dataset, corruption):
    for folder in dataset:
        if str(corruption) in folder.root:
            return folder
    return None
