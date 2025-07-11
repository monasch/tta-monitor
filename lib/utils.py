import os
import sys
import pdb
import torch
import numpy as np
import random 
import os

from typing import Dict, List, Tuple
from sklearn.metrics import roc_auc_score
import torch.nn as nn
import torch.utils.data as data
import logging
import argparse
import time 

from lib.load_dataset import load_source_dataset
from lib.methods.lgfe import LGFE
from lib.methods.vmfwe import vMFWE

def boolean_string(s):
    # to use --use_bn True or --use_bn False in the shell. See:
    # https://stackoverflow.com/questions/44561722/why-in-argparse-a-true-is-always-true
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    return s == 'True'

def convert_tensor_to_image(x: np.ndarray):
    """
    :param X: np.array of size (Batch, feature_dims, H, W) or (feature_dims, H, W)
    :return: X with (Batch, H, W, feature_dims) or (H, W, feature_dims) between 0:255, uint8
    """
    X = x.copy()
    X *= 255.0
    X = np.round(X)
    X = X.astype(np.uint8)
    if len(x.shape) == 3:
        X = np.transpose(X, [1, 2, 0])
    else:
        X = np.transpose(X, [0, 2, 3, 1])
    return X

def convert_image_to_tensor(x: np.ndarray):
    """
    :param X: np.array of size (Batch, H, W, feature_dims) between 0:255, uint8
    :return: X with (Batch, feature_dims, H, W) float between [0:1]
    """
    assert x.dtype == np.uint8
    X = x.copy()
    X = X.astype(np.float32)
    X /= 255.0
    X = np.transpose(X, [0, 3, 1, 2])
    return X

def majority_vote(x):
    return np.bincount(x).argmax()

def get_ensemble_paths(ensemble_dir):
    ensemble_subdirs = next(os.walk(ensemble_dir))[1]
    ensemble_subdirs.sort()
    ensemble_paths = []
    for j, dir in enumerate(ensemble_subdirs):  # for network j
        ensemble_paths.append(os.path.join(ensemble_dir, dir, 'ckpt.pth'))

    return ensemble_paths

def set_logger(log_file):
    logging.basicConfig(format='%(asctime)s %(name)s %(levelname)s %(message)s',
                        datefmt='%m/%d/%Y %I:%M:%S %p',
                        level=logging.INFO,
                        handlers=[logging.FileHandler(log_file, mode='w'),
                                  logging.StreamHandler(sys.stdout)]
                        )

def print_Linf_dists(X, X_test):
    logger = logging.getLogger()
    X_diff = (X - X_test).reshape(X.shape[0], -1)
    X_diff_abs = np.abs(X_diff)
    Linf_dist = X_diff_abs.max(axis=1)
    Linf_dist = Linf_dist[np.where(Linf_dist > 0.0)[0]]
    logger.info('The adversarial attacks distance: Max[L_inf]={}, E[L_inf]={}'.format(np.max(Linf_dist), np.mean(Linf_dist)))

def calc_attack_rate(y_preds: np.ndarray, y_orig_norm_preds: np.ndarray, y_gt: np.ndarray) -> float:
    """
    Args:
        y_preds: The adv image's final prediction after the defense method
        y_orig_norm_preds: The original image's predictions
        y_gt: The GT labels
        targeted: Whether or not the attack was targeted
    
    Returns: attack rate in %
    """
    f0_inds = []  # net_fail
    f1_inds = []  # net_succ
    f2_inds = []  # net_succ AND attack_flip

    for i in range(len(y_gt)):
        f1 = y_orig_norm_preds[i] == y_gt[i]
        f2 = f1 and y_preds[i] != y_orig_norm_preds[i]
        if f1:
            f1_inds.append(i)
        else:
            f0_inds.append(i)
        if f2:
            f2_inds.append(i)

    attack_rate = len(f2_inds) / len(f1_inds)
    return attack_rate

def get_all_files_recursive(path, suffix=None):
    files = []
    # r=root, d=directories, f=files
    for r, d, f in os.walk(path):
        for file in f:
            if suffix is None:
                files.append(os.path.join(r, file))
            elif '.' + suffix in file:
                files.append(os.path.join(r, file))
    return files

def convert_grayscale_to_rgb(x: np.ndarray) -> np.ndarray:
    """
    Converts a 2D image shape=(x, y) to a RGB image (x, y, 3).
    Args:
        x: gray image
    Returns: rgb image
    """
    return np.stack((x, ) * 3, axis=-1)

def inverse_map(x: dict) -> dict:
    """
    :param x: dictionary
    :return: inverse mapping, showing for each val its key
    """
    inv_map = {}
    for k, v in x.items():
        inv_map[v] = k
    return inv_map

def get_image_shape(dataset: str) -> Tuple[int, int, int]:
    if dataset in ['cifar10', 'cifar100', 'svhn']:
        return 32, 32, 3
    elif dataset == 'tiny_imagenet':
        return 64, 64, 3
    else:
        raise AssertionError('Unsupported dataset {}'.format(dataset))




def compute_cotta_threshold(source_model: torch.nn.Module, 
                            cfg,
                            device: torch.device = None):
    train_loader = load_source_dataset(dataset_name=cfg.CORRUPTION.DATASET,     
                                                        batch_size=cfg.TEST.BATCH_SIZE,
                                                        data_dir=cfg.DATA_DIR,
                                           )
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    confidence_scores = []
    with torch.no_grad():
        for i, data in enumerate(train_loader):
            imgs, labels = data[0], data[1]
            labels = labels.squeeze()
            output = source_model([img.to(device) for img in imgs]) if isinstance(imgs, list) else source_model(imgs.to(device))
            confidence = torch.softmax(output, dim=1)
            msp, _ = torch.max(confidence, dim=1)
            confidence_scores.append(msp)
            pass
    confidence_scores = torch.cat(confidence_scores)
    threshold = torch.quantile(confidence_scores, q=0.05) - 0.05
    return threshold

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

realmin = torch.ones(1) * 1e-10


def norm(input, p=2, dim=0, eps=1e-12):
    return input.norm(p, dim, keepdim=True).clamp(min=eps).expand_as(input)


def mkdirs(path):    
    if not os.path.exists(path):
        os.makedirs(path)


def dispersion(mu):
    mu = torch.nn.functional.normalize(mu, p=2, dim=-1)
    similarity_matrix = torch.matmul(mu, mu.T)
    angle_matrix = torch.arccos(similarity_matrix) * (180 / torch.pi)
    # Correctly use fill_diagonal_ to set diagonal elements to 0
    angle_matrix.fill_diagonal_(0)
    dispersion_value = torch.sum(angle_matrix) / (len(mu) * (len(mu) - 1))
    return dispersion_value.item()

def compute_similarity(features, labels, weight):
    label_list = list(np.arange(10))
    mean_features = torch.stack([features[labels == label].mean(0) for label in label_list])
    sim = torch.arccos(torch.sum(mean_features * weight, dim=-1)) * (180/torch.pi)

    return sim, mean_features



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


def get_fisher_vectors_orig(params, cfg, model):
    ewc_optimizer = torch.optim.SGD(params, 0.001)

    # compute fisher informatrix
    cfg.corruption = 'original'
    fisher_dataset, fisher_loader = prepare_test_data(cfg)
    fisher_dataset.set_dataset_size(cfg.FISHER_SIZE)
    fisher_dataset.switch_mode(True, False)
    fishers = {}
    train_loss_fn = nn.CrossEntropyLoss().cuda()
    for iter_, (images, targets) in enumerate(fisher_loader, start=1):      
        if cfg.gpu is not None:
            images = images.cuda(cfg.gpu, non_blocking=True)
        if torch.cuda.is_available():
            targets = targets.cuda(cfg.gpu, non_blocking=True)
        outputs = model(images)
        _, targets = outputs.max(1)
        loss = train_loss_fn(outputs, targets)
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                if iter_ > 1:
                    fisher = param.grad.data.clone().detach() ** 2 + fishers[name][0]
                else:
                    fisher = param.grad.data.clone().detach() ** 2
                if iter_ == len(fisher_loader):
                    fisher = fisher / iter_
                fishers.update({name: [fisher, param.data.clone().detach()]})
        ewc_optimizer.zero_grad()
    del ewc_optimizer

def get_fisher_vectors(model, params, fisher_amount, loader):
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ['TORCH_CUDA_DEBUG'] = '1'
    #model = eata.configure_model(model)
    #params, param_names = collect_params(model)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    ewc_optimizer = torch.optim.SGD(params, 0.001)
    fishers = {}
    train_loss_fn = nn.CrossEntropyLoss()#.cuda()
    for iter_, (images, targets) in enumerate(loader, start=1):
        images = images.to(device) #, non_blocking=True)
        outputs = model(images)
        _, targets = outputs.max(1)
        loss = train_loss_fn(outputs, targets)
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                if iter_ > 1:
                    fisher = (
                        param.grad.data.clone().detach() ** 2 + fishers[name][0]
                    )
                else:
                    fisher = param.grad.data.clone().detach() ** 2
                if iter_ * 64 >= fisher_amount: # loader uses a batch size of 64
                    fisher = fisher / iter_
                fishers.update({name: [fisher, param.data.clone().detach()]})
        ewc_optimizer.zero_grad()
        if iter_ * 64 >= fisher_amount:
            break
    
    del ewc_optimizer
    del loader

    return fishers
