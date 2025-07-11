import os
import argparse
import numpy as np
import pdb
import json
from argparse import Namespace
import timm

import torch
import torch.nn as nn

from lib.models.convnet import ConvNet
from lib.models.mnistconvnet import MNISTConvNet
from lib.models.LinLayer import Classifier
from lib.models.ResNet import ResNetModel

import robustbench
from robustbench.model_zoo.enums import ThreatModel

from wildtime.networks.article import ArticleNetwork
from wildtime.networks.fmow import FMoWNetwork
from wildtime.networks.yearbook import YearbookNetwork
from wildtime.networks.mimic import Transformer


def load_model(cfg):
    if cfg.MODEL.ARCH == "ConvNet":
        model = load_convnet(cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, cfg.CKPT_SEED, cfg.MODEL.CKPT).cuda()

    elif cfg.MODEL.ARCH == "YearbookNetwork":
        model = load_yearbooknetwork(cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, cfg.CKPT_SEED, cfg.MODEL.CKPT).cuda()

    elif cfg.MODEL.ARCH == "FMoWNetwork":
        model = load_fmownetwork(cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, cfg.CKPT_SEED, cfg.MODEL.CKPT).cuda()

    elif cfg.MODEL.ARCH == "ArticleNetwork":
        model = load_articlenetwork(cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, cfg.CKPT_SEED, cfg.MODEL.CKPT).cuda()

    elif cfg.MODEL.ARCH == "MIMICTransformer":
        model = load_mimictransformer(cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, cfg.CKPT_SEED, cfg.MODEL.CKPT).cuda()

    elif cfg.MODEL.ARCH == "MNISTConvNet":
        model = load_mnistconvnet(cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, cfg.CKPT_SEED, cfg.MODEL.CKPT).cuda()

    elif cfg.MODEL.ARCH == "FMoWClipLinLayer":
        model = load_fmowcliplinlayer(cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, cfg.CKPT_SEED, cfg.MODEL.CKPT).cuda()

    elif cfg.MODEL.ARCH == "MNISTClipLinLayer":
        model = load_mnistcliplinlayer(cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, cfg.CKPT_SEED, cfg.MODEL.CKPT).cuda()

    elif cfg.MODEL.ARCH == "EVISResNet":
        model = load_evisresnet(cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, cfg.CKPT_SEED, cfg.MODEL.CKPT).cuda()

    elif cfg.MODEL.ARCH == "CIFAR101Standard":
        # load the same model as for CIFAR-10-C
        model = robustbench.utils.load_model("Standard", cfg.CKPT_DIR, "cifar10", ThreatModel.corruptions).cuda()

    elif cfg.MODEL.ARCH == "ImageNetV2Standard_R50":
        model = robustbench.utils.load_model("Standard_R50", cfg.CKPT_DIR, "imagenet", ThreatModel.corruptions).cuda()

    elif cfg.MODEL.ARCH == "ImageNetVitbase_timm":
        model = timm.create_model("vit_base_patch16_224", pretrained=False)
        checkpoint = torch.load(f"{cfg.CKPT_DIR}/vit_base_patch16_224.pth")
        model.load_state_dict(checkpoint)

    elif cfg.MODEL.ARCH == "PACSResNet50":
        raise NotImplementedError("PACSResNet50 is not implemented")

    elif cfg.MODEL.ARCH == "VLCSResNet50":
        raise NotImplementedError("VLCSResNet50 is not implemented")

    else:
        model = robustbench.utils.load_model(
            cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions
        ).cuda()

    return model


pacs_corr2envs = {""}


def load_convnet(checkpoint_dir, dataset, ckpt_seed=1, ckpt=None):
    model = ConvNet(num_input_channels=3, num_classes=2)
    if ckpt is not None:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, ckpt)
    else:
        checkpoint_path = os.path.join(
            checkpoint_dir,
            dataset,
            f"{dataset}_ERM-train_update_iter=3000-lr=0.001-mini_batch_size=32-seed={ckpt_seed}-offline_time=1970",
        )
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.eval()


def load_yearbooknetwork(checkpoint_dir, dataset, ckpt_seed=1, ckpt=None):
    args = argparse.Namespace(**{"method": None})
    model = YearbookNetwork(args=args, num_input_channels=3, num_classes=2)
    if ckpt is not None:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, ckpt)
    else:
        checkpoint_path = os.path.join(
            checkpoint_dir,
            dataset,
            f"{dataset}_ERM-train_update_iter=3000-lr=0.001-mini_batch_size=32-seed={ckpt_seed}-offline_time=1970",
        )
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.eval()


def load_fmownetwork(checkpoint_dir, dataset, ckpt_seed=1, ckpt=None):
    args = argparse.Namespace(**{"method": None})
    model = FMoWNetwork(args).cuda()
    if ckpt is not None:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, ckpt)
    else:
        checkpoint_path = os.path.join(
            checkpoint_dir,
            dataset,
            f"{dataset}_ERM-train_update_iter=3000-lr=0.0001-mini_batch_size=64-seed={ckpt_seed}-offline_time=13",
        )
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.eval()


def load_fmowcliplinlayer(checkpoint_dir, dataset, ckpt_seed=1, ckpt=None):
    model = Classifier(input_dim=512, output_dim=62).cuda()
    if ckpt is not None:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, ckpt)
    else:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, f"fmow_clip_linear_seed={ckpt_seed}.pth")
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.eval()


def load_mimictransformer(checkpoint_dir, dataset, ckpt_seed=1, ckpt=None):
    args = argparse.Namespace(**{"method": None, "data_dir": "../../data/mimic"})
    model = Transformer(args, embedding_size=128, dropout=0.5, layers=2, heads=2).cuda()
    if ckpt is not None:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, ckpt)
    else:
        checkpoint_path = os.path.join(
            checkpoint_dir,
            dataset,
            f"{dataset}_ERM-train_update_iter=3000-lr=0.0005-mini_batch_size=128-seed={ckpt_seed}-eval_fix_time=2011",
        )
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.eval()


def load_mnistconvnet(checkpoint_dir, dataset, ckpt_seed=1, ckpt=None):
    model = MNISTConvNet()
    if ckpt is not None:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, ckpt)
    else:
        checkpoint_path = os.path.join(
            checkpoint_dir, dataset, f"{dataset}_convnet_epochs=20_lr=0.001_seed={ckpt_seed}.pt"
        )
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.eval()


def load_mnistcliplinlayer(checkpoint_dir, dataset, ckpt_seed=1, ckpt=None):
    model = Classifier(input_dim=1024, output_dim=10).cuda()
    if ckpt is not None:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, ckpt)
    else:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, f"mnist_clip_linear_seed={ckpt_seed}.pth")
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.eval()


def load_articlenetwork(checkpoint_dir, dataset, ckpt_seed=1, ckpt=None):
    args = argparse.Namespace(**{"method": None, "num_classes": 11 if dataset == "huffpost" else 172})
    model = ArticleNetwork(num_classes=args.num_classes).cuda()
    if ckpt is not None:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, ckpt)
    else:
        if dataset == "huffpost":
            checkpoint_path = os.path.join(
                checkpoint_dir,
                dataset,
                f"{dataset}_ERM-train_update_iter=6000-lr=2e-05-mini_batch_size=32-seed={ckpt_seed}-eval_fix_time=2015",
            )
        elif dataset == "arxiv":
            checkpoint_path = os.path.join(
                checkpoint_dir,
                dataset,
                f"{dataset}_ERM-train_update_iter=6000-lr=2e-05-mini_batch_size=64-seed={ckpt_seed}-eval_fix_time=2016",
            )

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    # pdb.set_trace()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.eval()


def load_evisresnet(checkpoint_dir, dataset, ckpt_seed=1, ckpt=None):
    model = ResNetModel(num_classes=10).cuda()
    if ckpt is not None:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, ckpt)
    else:
        checkpoint_path = os.path.join(checkpoint_dir, dataset, f"evis_{ckpt_seed-1}.pth")
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model.eval()
