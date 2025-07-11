import logging
import numpy as np
import pdb
import os

import torch
import torch.optim as optim
import torch.nn as nn

from lib.methods import tent
from lib.methods import norm
from lib.methods import cotta
from lib.methods import lgfe
from lib.methods import vmfwe
from lib.methods import eata
from lib.methods import lame
from lib.methods import shot
from lib.methods import t3a
from lib.methods import sar
from lib.methods import rotta
from lib import utils
from lib.load_model import load_model
from lib.load_dataset import load_dataset, load_calibration_dataset
from lib.conf import cfg, load_cfg_fom_args
from lib.evaluation import get_accuracy
from lib.calibration import calibrate_on_source


logger = logging.getLogger(__name__)


def evaluate(description):
    load_cfg_fom_args(description)
    utils.set_random_seed(cfg.RNG_SEED)

    # configure model
    base_model = load_model(cfg).cuda()
    if cfg.MODEL.ADAPTATION == "source":
        logger.info("test-time adaptation: NONE")
        model = setup_source(base_model)
    if cfg.MODEL.ADAPTATION == "norm":
        logger.info("test-time adaptation: NORM")
        model = setup_norm(base_model)
    if cfg.MODEL.ADAPTATION == "tent":
        logger.info("test-time adaptation: TENT")
        model = setup_tent(base_model)
    if cfg.MODEL.ADAPTATION == "cotta":
        logger.info("test-time adaptation: CoTTA")
        model = setup_cotta(base_model)
    if cfg.MODEL.ADAPTATION == "eta":
        logger.info("test-time adaptation: ETA")
        model = setup_eta(base_model)

    if cfg.MODEL.ADAPTATION == "lame":
        logger.info("test-time adaptation: LAME")
        model = setup_lame(base_model)

    if cfg.MODEL.ADAPTATION == "shot":
        logger.info("test-time adaptation: SHOT")
        model = setup_shot(base_model)

    if cfg.MODEL.ADAPTATION == "t3a":
        logger.info("test-time adaptation: T3A")
        model = setup_t3a(base_model)

    if cfg.MODEL.ADAPTATION == "sar":
        logger.info("test-time adaptation: SAR")
        model = setup_sar(base_model)

    if cfg.MODEL.ADAPTATION == "rotta":
        logger.info("test-time adaptation: RoTTA")
        model = setup_rotta(base_model)

    if cfg.MODEL.ADAPTATION == "lgfe":
        logger.info("test-time adaptation: LGFE")
        model = setup_lgfe(base_model)

    if cfg.MODEL.ADAPTATION == "vmfwe":
        logger.info("test-time adaptation: vMFWE")
        model = setup_vmfwe(base_model)

    print(f"{cfg.MODEL.ADAPTATION} -------- batch size {cfg.TEST.BATCH_SIZE}")
    logger.info("********* CALIBRATION **********")

    calib_dict = calibrate_on_source(cfg)
    for k, v in calib_dict.items():
        if isinstance(v, torch.Tensor):
            if v.numel() == 1 and torch.is_floating_point(v):
                logger.info(f"{k}: {v.item():.6f}")

    if cfg.TEST.SAVE:
        save_path = os.path.join(cfg.SAVE_PATH, f"saved/{cfg.CORRUPTION.DATASET}/{cfg.MODEL.ADAPTATION}{cfg.RUN_NAME}")
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        torch.save(calib_dict, f"{save_path}/calib.pt")

    logger.info("********* ADAPTATION **********")

    # evaluate on each severity and type of corruption in turn
    accs = []
    times = []

    if cfg.MONITORING.CONT_CALIB:
        calib_data = load_calibration_dataset(
            dataset_name=cfg.CORRUPTION.DATASET,
            n_examples=cfg.MONITORING.CALIB_SIZE,
            data_dir=cfg.DATA_DIR,
            calib_seed=cfg.MONITORING.CALIB_SEED,
        )
    else:
        calib_data = None

    t_counter = 0
    for i_c, corruption_type in enumerate(cfg.CORRUPTION.TYPE):

        # introduce label shift at one point
        if cfg.CORRUPTION.ADD_LABEL_SHIFT <= i_c:
            batch_order = "by_class"
            logger.info(f"Introducing LABEL SHIFT")

        else:
            batch_order = cfg.TEST.BATCH_ORDER

        if cfg.TEST.RESET == "new_corruption":
            model.reset()
            logger.info(f"RESETTING model at corruption {corruption_type}")

        else:
            logger.warning(f"NOT resetting model at corruption {corruption_type}")

        for i_s, severity in enumerate(cfg.CORRUPTION.SEVERITY):
            if cfg.TEST.RESET == "new_severity":
                model.reset()
                logger.info(f"RESETTING model at severity {severity}")
            else:
                logger.warning(f"NOT resetting model at severity {severity}")

            # pdb.set_trace()
            test_loader = load_dataset(
                dataset_name=cfg.CORRUPTION.DATASET,
                corruptions=corruption_type,
                n_examples=cfg.CORRUPTION.NUM_EX,
                batch_size=cfg.TEST.BATCH_SIZE,
                severity=severity,
                data_dir=cfg.DATA_DIR,
                batch_order=batch_order,
                subsample_p=cfg.TEST.SUBSAMPLE_P,
                data_seed=cfg.RNG_SEED,
                calib_seed=cfg.MONITORING.CALIB_SEED,
                n_examples_calib=cfg.MONITORING.CALIB_SIZE,
            )

            if cfg.TEST.SAVE:

                save_path = os.path.join(
                    cfg.SAVE_PATH,
                    f"saved/{cfg.CORRUPTION.DATASET}/{cfg.MODEL.ADAPTATION}{cfg.RUN_NAME}/{corruption_type}/{severity}/",
                )
                if not os.path.exists(save_path):
                    os.makedirs(save_path)
                save = save_path + str(cfg.CKPT_SEED) + str(cfg.MODEL.CKPT)

            else:
                save = None

            acc, time, metrics, (outputs, labels), t_counter = get_accuracy(
                model,
                test_loader,
                save=save,
                calib_data=calib_data,
                calibration=cfg.MONITORING.CONT_CALIB,
                q_value=calib_dict["q"],
                calibration_proc=cfg.MONITORING.CONT_CALIB_PROC,
                cutoff_fdp=cfg.MONITORING.FDP_CUTOFF,
                cutoff_fdp_cont_calib_delta=cfg.MONITORING.FDP_CUTOFF_CONT_CALIB_DELTA,
                calib_data_E_hat=calib_dict["E_hat"],
                calib_data_q_hat=calib_dict["q_hat"],
                loss_type=cfg.MONITORING.E,
                t_counter=t_counter,
                e_hat_type=cfg.MONITORING.E_HAT,
                error_dist_type=cfg.MONITORING.ERROR_DIST,
                source_model=True if cfg.MODEL.ADAPTATION == "source" else False,
                q_hat_min=cfg.MONITORING.Q_HAT_MIN,
                q_hat_max=cfg.MONITORING.Q_HAT_MAX,
                q_hat_step=cfg.MONITORING.Q_HAT_STEP,
            )

            accs.append(acc)
            times += time
            # err = 1. - acc

            logger.info(f"accuracy % [{severity}][{corruption_type}]: {acc:.2%}")
            # logger.info(f"error %: {err:.2%}")

    logger.info(f"*** mean runtime {cfg.MODEL.ADAPTATION}: {np.mean(times[1:]):.2}s ***")
    logger.info(f"--- mean accuracy % {cfg.MODEL.ADAPTATION}: {np.mean(accs):.2%} ---")


def setup_source(model):
    """Set up the baseline source model without adaptation."""
    setattr(model, "reset", lambda: None)
    model.eval()
    logger.info(f"model for evaluation: %s", model)
    return model


def setup_norm(model):
    """Set up test-time normalization adaptation.

    Adapt by normalizing features with test batch statistics.
    The statistics are measured independently for each batch;
    no running average or other cross-batch estimation is used.
    """
    norm_model = norm.Norm(model)
    logger.info(f"model for adaptation: %s", model)
    stats, stat_names = norm.collect_stats(model)
    logger.info(f"stats for adaptation: %s", stat_names)
    return norm_model


def setup_tent(model):
    """Set up tent adaptation.

    Configure the model for training + feature modulation by batch statistics,
    collect the parameters for feature modulation by gradient optimization,
    set up the optimizer, and then tent the model.
    """
    model = tent.configure_model(model)
    params, param_names = tent.collect_params(model)
    optimizer = setup_optimizer(params)
    tent_model = tent.Tent(model, optimizer, steps=cfg.OPTIM.STEPS, episodic=cfg.MODEL.EPISODIC)
    logger.info(f"model for adaptation: %s", model)
    logger.info(f"params for adaptation: %s", param_names)
    logger.info(f"optimizer for adaptation: %s", optimizer)
    return tent_model


def setup_cotta(model):
    """Set up tent adaptation.

    Configure the model for training + feature modulation by batch statistics,
    collect the parameters for feature modulation by gradient optimization,
    set up the optimizer, and then tent the model.
    """
    model = cotta.configure_model(model)
    params, param_names = cotta.collect_params(model)
    optimizer = setup_optimizer(params)
    cotta_model = cotta.CoTTA(
        model,
        optimizer,
        steps=cfg.OPTIM.STEPS,
        episodic=cfg.MODEL.EPISODIC,
        mt_alpha=cfg.OPTIM.MT,
        rst_m=cfg.OPTIM.RST,
        ap=cfg.OPTIM.AP,
        dataset=cfg.CORRUPTION.DATASET,
    )
    logger.info(f"model for adaptation: %s", model)
    logger.info(f"params for adaptation: %s", param_names)
    logger.info(f"optimizer for adaptation: %s", optimizer)
    return cotta_model


def setup_eta(model):
    """Set up eta adaptation."""
    eta_model = eata.EATA(model, cfg)

    return eta_model


def setup_lame(model):
    """Set up eta adaptation."""
    # torch.backends.cudnn.benchmark = True
    lame_model = lame.LAME(model, cfg)

    logger.info(f"model for adaptation: %s", model)
    # logger.info(f"params for adaptation: %s", param_names)
    # logger.info(f"optimizer for adaptation: %s", optimizer)
    return lame_model


def setup_shot(model):
    """Set up shot adaptation."""
    # torch.backends.cudnn.benchmark = True
    shot_model = shot.SHOT(model, cfg)

    logger.info(f"model for adaptation: %s", model)
    # logger.info(f"params for adaptation: %s", param_names)
    # logger.info(f"optimizer for adaptation: %s", optimizer)
    return shot_model


def setup_t3a(model):
    """Set up t3a adaptation."""
    # torch.backends.cudnn.benchmark = True
    t3a_model = t3a.T3A(model, cfg)

    logger.info(f"model for adaptation: %s", model)
    # logger.info(f"params for adaptation: %s", param_names)
    # logger.info(f"optimizer for adaptation: %s", optimizer)
    return t3a_model


def setup_sar(model):
    """Set up sar adaptation."""
    # torch.backends.cudnn.benchmark = True
    sar_model = sar.SAR(model, cfg)

    logger.info(f"model for adaptation: %s", model)
    # logger.info(f"params for adaptation: %s", param_names)
    # logger.info(f"optimizer for adaptation: %s", optimizer)
    return sar_model


def setup_rotta(model):
    """Set up rotta adaptation.

    Configure the model for training + feature modulation by batch statistics,
    collect the parameters for feature modulation by gradient optimization,
    set up the optimizer, and then rotta the model.
    """
    # model = rotta.configure_model(model)
    # params, param_names = rotta.collect_params(model)
    # optimizer = setup_optimizer(params)
    # pdb.set_trace()
    # optimizer = build_optimizer(cfg)
    optimizer_call = setup_optimizer
    rotta_model = rotta.RoTTA(cfg, model, optimizer_call)
    params, param_names = rotta_model.collect_params(rotta_model.model)

    logger.info(f"model for adaptation: %s", model)
    logger.info(f"params for adaptation: %s", param_names)
    logger.info(f"optimizer for adaptation: %s", optimizer_call)
    return rotta_model


def setup_lgfe(model):
    """ """
    lgfe_model = lgfe.LGFE(
        model=model,
        s=cfg.LGFE.S,
        cov_structure=cfg.LGFE.COVSTRUCTURE,
        steps=cfg.OPTIM.STEPS,
        prediction_mode=cfg.LGFE.PREDICTION_MODE,
        mean_init_mode=cfg.LGFE.MEAN_INIT_MODE,
        learn_mu_0=cfg.LGFE.LEARN_MU_0,
        learn_sigma_trans=cfg.LGFE.LEARN_TRANS_NOISE,
        learn_sigma_obs=cfg.LGFE.LEARN_OBS_NOISE,
        learn_sigma_0=cfg.LGFE.LEARN_0_NOISE,
        learn_pi=cfg.LGFE.LEARN_PI,
        jitter=cfg.LGFE.JITTER,
        reg_jitter=cfg.LGFE.REG_JITTER,
        regularization=cfg.LGFE.REGULARIZATION,
        inv_prior_only=cfg.LGFE.INV_PRIOR,
        batch_norm=cfg.LGFE.BATCH_NORM,
        eps=cfg.BN.EPS,
        momentum=cfg.BN.MOM,
        ckpt=cfg.MODEL.CKPT,
        episodic=cfg.MODEL.EPISODIC,
        reset_every=cfg.MODEL.RESET_EVERY,
        normalize=cfg.LGFE.NORMALIZE,
        sample=cfg.LGFE.SAMPLE,
    )

    logger.info(f"model for adaptation: %s", model)
    if cfg.LGFE.BATCH_NORM:
        stats, stat_names = lgfe_model.collect_stats(lgfe_model.model)
        logger.info(f"stats for adaptation: %s", stat_names)
    return lgfe_model


def setup_vmfwe(model):
    """ """
    vmfwe_model = vmfwe.vMFWE(
        model=model,
        s=cfg.LGFE.S,
        steps=cfg.OPTIM.STEPS,
        prediction_mode=cfg.LGFE.PREDICTION_MODE,
        mean_init_mode=cfg.LGFE.MEAN_INIT_MODE,
        jitter=cfg.LGFE.JITTER,
        batch_norm=cfg.LGFE.BATCH_NORM,
        eps=cfg.BN.EPS,
        momentum=cfg.BN.MOM,
        ckpt=cfg.MODEL.CKPT,
        episodic=cfg.MODEL.EPISODIC,
        reset_every=cfg.MODEL.RESET_EVERY,
        class_specific_kappa_obs=cfg.LGFE.K_KAPPA_OBS,
        class_specific_kappa_trans=cfg.LGFE.K_KAPPA_TRANS,
        compute_log_partition=cfg.LGFE.COMPUTE_LOG_PARTITION,
        learn_mu_0=cfg.LGFE.LEARN_MU_0,
        learn_kappa_trans=cfg.LGFE.LEARN_TRANS_NOISE,
        learn_kappa_obs=cfg.LGFE.LEARN_OBS_NOISE,
        learn_kappa_0=cfg.LGFE.LEARN_0_NOISE,
        learn_pi=cfg.LGFE.LEARN_PI,
        trans_noise_init=cfg.LGFE.TRANS_NOISE_INIT,
        reset_kappa_obs=cfg.LGFE.RESET_OBS_NOISE,
        reset_kappa_trans=cfg.LGFE.RESET_TRANS_NOISE,
        obs_noise_init=cfg.LGFE.OBS_NOISE_INIT,
        sample=cfg.LGFE.SAMPLE,
        return_logits=cfg.LGFE.RETURN_LOGITS,
    )

    logger.info(f"model for adaptation: %s", model)
    if cfg.LGFE.BATCH_NORM:
        stats, stat_names = vmfwe_model.collect_stats(vmfwe_model.model)
        logger.info(f"stats for adaptation: %s", stat_names)
    return vmfwe_model


def build_optimizer(cfg):
    def optimizer(params):
        if cfg.OPTIM.METHOD == "Adam":
            return optim.Adam(params, lr=cfg.OPTIM.LR, betas=(cfg.OPTIM.BETA, 0.999), weight_decay=cfg.OPTIM.WD)
        elif cfg.OPTIM.METHOD == "SGD":
            return optim.SGD(
                params,
                lr=cfg.OPTIM.LR,
                momentum=cfg.OPTIM.MOMENTUM,
                dampening=cfg.OPTIM.DAMPENING,
                weight_decay=cfg.OPTIM.WD,
                nesterov=cfg.OPTIM.NESTEROV,
            )
        else:
            raise NotImplementedError

    return optimizer


def setup_optimizer(params):
    """Set up optimizer for tent adaptation.

    Tent needs an optimizer for test-time entropy minimization.
    In principle, tent could make use of any gradient optimizer.
    In practice, we advise choosing Adam or SGD+momentum.
    For optimization settings, we advise to use the settings from the end of
    trainig, if known, or start with a low learning rate (like 0.001) if not.

    For best results, try tuning the learning rate and batch size.
    """
    if cfg.OPTIM.METHOD == "Adam":
        return optim.Adam(params, lr=cfg.OPTIM.LR, betas=(cfg.OPTIM.BETA, 0.999), weight_decay=cfg.OPTIM.WD)
    elif cfg.OPTIM.METHOD == "SGD":
        return optim.SGD(
            params,
            lr=cfg.OPTIM.LR,
            momentum=cfg.OPTIM.MOMENTUM,
            dampening=cfg.OPTIM.DAMPENING,
            weight_decay=cfg.OPTIM.WD,
            nesterov=cfg.OPTIM.NESTEROV,
        )
    else:
        raise NotImplementedError


if __name__ == "__main__":
    evaluate('"evaluation.')
