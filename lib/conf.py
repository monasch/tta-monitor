# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration file (powered by YACS)."""

import argparse
import os
import sys
import logging
import random
import torch
import numpy as np
from datetime import datetime
from iopath.common.file_io import g_pathmgr
from yacs.config import CfgNode as CfgNode


# Global config object (example usage: from core.config import cfg)
_C = CfgNode()
cfg = _C


# ----------------------------- Model options ------------------------------- #
_C.MODEL = CfgNode()

# Check https://github.com/RobustBench/robustbench for available models
_C.MODEL.ARCH = "ConvNet"

# Choice of (source, norm, tent)
# - source: baseline without adaptation
# - norm: test-time normalization
# - tent: test-time entropy minimization (ours)
_C.MODEL.ADAPTATION = "source"

# By default tent is online, with updates persisting across batches.
# To make adaptation episodic, and reset the model for each batch, choose True.
_C.MODEL.EPISODIC = False
_C.MODEL.RESET_EVERY = None
_C.MODEL.CKPT = None

# ----------------------------- Corruption options -------------------------- #
_C.CORRUPTION = CfgNode()

# Dataset for evaluation
_C.CORRUPTION.DATASET = "cifar10"

# Check https://github.com/hendrycks/robustness for corruption details
_C.CORRUPTION.TYPE = [
    1970,
    1971,
    1972,
    1973,
    1974,
    1975,
    1976,
    1977,
    1978,
    1979,
    1980,
    1981,
    1982,
    1983,
    1984,
    1985,
    1986,
    1987,
    1988,
    1989,
    1990,
    1991,
    1992,
    1993,
    1994,
    1995,
    1996,
    1997,
    1998,
    1999,
    2000,
    2001,
    2002,
    2003,
    2004,
    2005,
    2006,
    2007,
    2008,
    2009,
    2010,
    2011,
    2012,
    2013,
]
_C.CORRUPTION.SEVERITY = [5]

# Number of examples to evaluate (10000 for all samples in CIFAR-10)
_C.CORRUPTION.NUM_EX = 10000

# for RoTTA method required
_C.CORRUPTION.NUM_CLASS = 0

_C.CORRUPTION.ADD_LABEL_SHIFT = 9999

# ------------------------------- Batch norm options ------------------------ #
_C.BN = CfgNode()

# BN epsilon
_C.BN.EPS = 1e-5

# BN momentum (BN momentum in PyTorch = 1 - BN momentum in Caffe2)
_C.BN.MOM = 0.1

# ------------------------------- Optimizer options ------------------------- #
_C.OPTIM = CfgNode()

# Number of updates per batch
_C.OPTIM.STEPS = 1

# Learning rate
_C.OPTIM.LR = 1e-3

# Choices: Adam, SGD
_C.OPTIM.METHOD = "Adam"

# Beta
_C.OPTIM.BETA = 0.9

# Momentum
_C.OPTIM.MOMENTUM = 0.9

# Momentum dampening
_C.OPTIM.DAMPENING = 0.0

# Nesterov momentum
_C.OPTIM.NESTEROV = True

# L2 regularization
_C.OPTIM.WD = 0.0

# COTTA
_C.OPTIM.MT = 0.999  # EMA factor (alpha in paper)
_C.OPTIM.RST = 0.01  # restoration factor, dependent on data set
_C.OPTIM.AP = 0.92  # augmentation threshold


# ------------------------------- Monitoring --------------------------- #
_C.MONITORING = CfgNode()

# general
_C.MONITORING.EPSILON_TOL = 0.1
_C.MONITORING.ERROR_DIST = "quantile"  # expectations
_C.MONITORING.E_HAT = "max_class_prob"  # what to use for the error estimator?
_C.MONITORING.E = "true_class_prob"  # "0_1_loss" 'brier_score'


# Calibration
_C.MONITORING.CONT_CALIB = False
_C.MONITORING.CALIB_SIZE = 1000
_C.MONITORING.CALIB_SEED = 0
_C.MONITORING.FDP_CUTOFF = 0.2
_C.MONITORING.FDP_CUTOFF_CONT_CALIB_DELTA = None
_C.MONITORING.CALIB_PROC = "max_f1"  #'jpmorgan' # ours
_C.MONITORING.CONT_CALIB_PROC = "max_f1"

# _C.MONITORING.Q_MIN = 0.01
# _C.MONITORING.Q_MAX = 0.9
# _C.MONITORING.Q_STEP = 0.01

# _C.MONITORING.Q_HAT_MIN = 0.01
# _C.MONITORING.Q_HAT_MAX = 0.9
# _C.MONITORING.Q_HAT_STEP = 0.001

_C.MONITORING.Q_MIN = 0.01
_C.MONITORING.Q_MAX = 0.9
_C.MONITORING.Q_STEP = 0.01

_C.MONITORING.Q_HAT_MIN = 0.001
_C.MONITORING.Q_HAT_MAX = 0.99
_C.MONITORING.Q_HAT_STEP = 0.001

# _C.MONITORING.Q_HAT_MIN = 0.0001
# _C.MONITORING.Q_HAT_MAX = 0.9999
# _C.MONITORING.Q_HAT_STEP = 0.0001

_C.MONITORING.ALPHA_PROD_1 = 0.15  # for conjugate-mix EB CS
_C.MONITORING.ALPHA_PROD_2 = 0.025  # for Hoeffdings L_1
_C.MONITORING.ALPHA_SOURCE = 0.025  # for Hoeffdings U_source

_C.MONITORING.CS = "predictably-mixed"


# ------------------------------- LGFE options --------------------------- #
_C.LGFE = CfgNode()

# general
_C.LGFE.S = 3
_C.LGFE.BATCH_NORM = False
_C.LGFE.PREDICTION_MODE = "post_mean"
_C.LGFE.MEAN_INIT_MODE = "last_mean"

# Gaussian
_C.LGFE.COVSTRUCTURE = "full"
_C.LGFE.JITTER = 1e-5
_C.LGFE.REG_JITTER = 1e-5
_C.LGFE.REGULARIZATION = "jitter"
_C.LGFE.INV_PRIOR = False
_C.LGFE.NORMALIZE = True

# von Mises-Fisher
_C.LGFE.K_KAPPA_OBS = False
_C.LGFE.K_KAPPA_TRANS = False
_C.LGFE.COMPUTE_LOG_PARTITION = True
_C.LGFE.LEARN_MU_0 = True
_C.LGFE.LEARN_0_NOISE = True
_C.LGFE.LEARN_TRANS_NOISE = True
_C.LGFE.LEARN_OBS_NOISE = True
_C.LGFE.LEARN_PI = True
_C.LGFE.RESET_OBS_NOISE = False
_C.LGFE.RESET_TRANS_NOISE = False
_C.LGFE.TRANS_NOISE_INIT = 100
_C.LGFE.OBS_NOISE_INIT = 100
_C.LGFE.SAMPLE = False
_C.LGFE.RETURN_LOGITS = True

# ------------------------------- EATA options --------------------------- #
_C.EATA = CfgNode()
_C.EATA.FISHER_SIZE = 2000
_C.EATA.FISHER_ALPHA = 1
_C.EATA.E_MARGIN = 0.12041199826  # 0.4 * np.log(K) / hyper-parameter E_0 (Eqn. 3)
_C.EATA.D_MARGIN = 0.4  # hyper-parameter epsilon for consine simlarity thresholding (Eqn. 5)
_C.EATA.GPU = "cuda"

# ------------------------------- LAME options --------------------------- #
_C.LAME = CfgNode()
_C.LAME.AFFINITY_TYPE = "knn"
_C.LAME.SIGMA = 1
_C.LAME.KNN = 5

# ------------------------------- SHOT options --------------------------- #
_C.SHOT = CfgNode()
_C.SHOT.BETA = 0.1
_C.SHOT.update_bn_only = False

# ------------------------------- T3A options --------------------------- #
_C.T3A = CfgNode()
_C.T3A.FILTER_K = None
_C.T3A.CACHED_LOADER = False

# ------------------------------- SAR options --------------------------- #
_C.SAR = CfgNode()
_C.SAR.MARGIN_E0 = 0.12041199826
_C.SAR.P = 0.05


# ------------------------------- RoTTA options --------------------------- #
_C.RoTTA = CfgNode()
_C.RoTTA.MEMORY_SIZE = 64
_C.RoTTA.LAMBDA_T = 1.0
_C.RoTTA.LAMBDA_U = 1.0
_C.RoTTA.NU = 0.001
_C.RoTTA.UPDATE_FREQUENCY = 64
_C.RoTTA.ALPHA = 0.05


# ------------------------------- Testing options --------------------------- #
_C.TEST = CfgNode()

# Batch size for evaluation (and updates for norm + tent)
_C.TEST.BATCH_SIZE = 128
_C.TEST.RESET = None
_C.TEST.SAVE = None
_C.TEST.SHUFFLE = False
_C.TEST.LABEL_SHIFT = False
_C.TEST.BATCH_ORDER = "uniform"
_C.TEST.SUBSAMPLE_P = None

# --------------------------------- CUDNN options --------------------------- #
_C.CUDNN = CfgNode()

# Benchmark to select fastest CUDNN algorithms (best for fixed input sizes)
_C.CUDNN.BENCHMARK = True

# ---------------------------------- Misc options --------------------------- #

# Optional description of a config
_C.DESC = ""

# Note that non-determinism is still present due to non-deterministic GPU ops
_C.RNG_SEED = 1

# Output directory
_C.SAVE_DIR = "./output"

# Data directory
_C.DATA_DIR = "../../data/Wild-Time"

# Weight directory
_C.CKPT_DIR = "/nvmestore/mschirm/ckpt"

# Seed of trained model
_C.CKPT_SEED = 1

# Log destination (in SAVE_DIR)
_C.LOG_DEST = "log.txt"

# Log datetime
_C.LOG_TIME = ""
_C.RUN_NAME = ""
_C.SAVE_PATH = ""

# # Config destination (in SAVE_DIR)
# _C.CFG_DEST = "cfg.yaml"

# --------------------------------- Default config -------------------------- #
_CFG_DEFAULT = _C.clone()
_CFG_DEFAULT.freeze()


def assert_and_infer_cfg():
    """Checks config values invariants."""
    err_str = "Unknown adaptation method."
    assert _C.MODEL.ADAPTATION in ["source", "norm", "tent"]
    err_str = "Log destination '{}' not supported"
    assert _C.LOG_DEST in ["stdout", "file"], err_str.format(_C.LOG_DEST)


def merge_from_file(cfg_file):
    with g_pathmgr.open(cfg_file, "r") as f:
        cfg = _C.load_cfg(f)
    _C.merge_from_other_cfg(cfg)


def dump_cfg():
    """Dumps the config to the output directory."""
    cfg_file = os.path.join(_C.SAVE_DIR, _C.CFG_DEST)
    with g_pathmgr.open(cfg_file, "w") as f:
        _C.dump(stream=f)


def load_cfg(out_dir, cfg_dest="config.yaml"):
    """Loads config from specified output directory."""
    cfg_file = os.path.join(out_dir, cfg_dest)
    merge_from_file(cfg_file)


def reset_cfg():
    """Reset config to initial state."""
    cfg.merge_from_other_cfg(_CFG_DEFAULT)


def load_cfg_fom_args(description="Config options."):
    """Load config from command line args and set any specified options."""
    current_time = datetime.now().strftime("%y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cfg", dest="cfg_file", type=str, required=True, help="Config file location")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER, help="See conf.py for all options")
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    args = parser.parse_args()

    merge_from_file(args.cfg_file)
    cfg.merge_from_list(args.opts)

    log_dest = os.path.basename(args.cfg_file)
    log_dest = log_dest.replace(".yaml", "_{}.txt".format(current_time))
    log_dir = os.path.join(cfg.SAVE_DIR, cfg.CORRUPTION.DATASET, cfg.MODEL.ADAPTATION)

    # g_pathmgr.mkdirs(cfg.SAVE_DIR)
    g_pathmgr.mkdirs(log_dir)
    cfg.LOG_TIME, cfg.LOG_DEST = current_time, log_dest
    cfg.freeze()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(filename)s: %(lineno)4d]: %(message)s",
        datefmt="%y/%m/%d %H:%M:%S",
        handlers=[logging.FileHandler(os.path.join(log_dir, cfg.LOG_DEST)), logging.StreamHandler()],
    )

    np.random.seed(cfg.RNG_SEED)
    torch.manual_seed(cfg.RNG_SEED)
    random.seed(cfg.RNG_SEED)
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK

    logger = logging.getLogger(__name__)
    version = [torch.__version__, torch.version.cuda, torch.backends.cudnn.version()]
    logger.info("PyTorch Version: torch={}, cuda={}, cudnn={}".format(*version))
    logger.info(cfg)
