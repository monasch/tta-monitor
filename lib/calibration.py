import numpy as np
import torch


from lib import utils
from lib.load_model import load_model
from lib.load_dataset import load_calibration_dataset
import lib.evaluation as eval
from lib.methods import t3a


def calibrate_on_source(cfg):
    calib_dict = {}
    utils.set_random_seed(cfg.MONITORING.CALIB_SEED)

    calib_data = load_calibration_dataset(
        dataset_name=cfg.CORRUPTION.DATASET,
        n_examples=cfg.MONITORING.CALIB_SIZE,
        data_dir=cfg.DATA_DIR,
        calib_seed=cfg.MONITORING.CALIB_SEED,
    )

    # configure model
    base_model = load_model(cfg).cuda()
    if cfg.MODEL.ADAPTATION == "t3a" and cfg.MONITORING.E_HAT == "min_proto_dist":
        model = setup_t3a(base_model, cfg)
    else:
        model = setup_source(base_model)

    if cfg.MODEL.ADAPTATION == "t3a" and cfg.MONITORING.E_HAT == "min_proto_dist":
        logits, labels, min_proto_dist = eval.forward_pass_t3a_min_proto_dist(model, calib_data)
    else:
        logits, labels = eval.forward_pass(model, calib_data)

    if cfg.MODEL.ADAPTATION == "lame":
        assert cfg.MONITORING.E_HAT == "max_class_prob_lame"
    else:
        assert cfg.MONITORING.E_HAT != "max_class_prob_lame"

    if cfg.MODEL.ADAPTATION == "vmfwe" and cfg.MONITORING.E_HAT == "max_class_prob":
        assert cfg.MONITORING.Q_HAT_MAX == 0.9999
        assert cfg.MONITORING.Q_HAT_STEP == 0.0001

    # get E_hat
    if cfg.MONITORING.E_HAT == "max_class_prob" or cfg.MONITORING.E_HAT == "min_proto_dist_test_only":
        E_hat = eval.compute_probs_error_max(logits)
    elif cfg.MONITORING.E_HAT == "max_class_prob_lame":
        E_hat = eval.compute_probs_error_max(logits)
    elif cfg.MONITORING.E_HAT == "entropy":
        E_hat = eval.compute_entropy(logits)
    elif cfg.MONITORING.E_HAT == "energy":
        E_hat = eval.compute_energy_score(logits)
    elif cfg.MONITORING.E_HAT == "min_proto_dist":
        E_hat = min_proto_dist.detach().cpu()
    else:
        raise ValueError("unknown option for error estimator / loss proxy")

    if "max_class_prob" in cfg.MONITORING.E_HAT or cfg.MONITORING.E_HAT == "min_proto_dist_test_only":
        q_hat = torch.arange(cfg.MONITORING.Q_HAT_MIN, cfg.MONITORING.Q_HAT_MAX, cfg.MONITORING.Q_HAT_STEP)
    else:
        E_hat_min, E_hat_max = E_hat.min(), E_hat.max()
        q_hat = torch.arange(E_hat_min, E_hat_max, cfg.MONITORING.Q_HAT_STEP)

    # get E
    error_01 = eval.compute_0_1_loss(logits, labels)
    if cfg.MONITORING.E == "true_class_prob":
        q = torch.arange(cfg.MONITORING.Q_MIN, cfg.MONITORING.Q_MAX, cfg.MONITORING.Q_STEP)
        E = eval.compute_probs_error_true(logits, labels)
    elif cfg.MONITORING.E == "brier_score":
        q = torch.arange(cfg.MONITORING.Q_MIN, cfg.MONITORING.Q_MAX, cfg.MONITORING.Q_STEP)
        E = eval.compute_brier_score(logits, labels)
    elif cfg.MONITORING.E == "0_1_loss":
        q = torch.Tensor([0.5])
        E = error_01
    else:
        raise ValueError("unknown option for true error")

    power = eval.compute_power(E=E, E_hat=E_hat, q=q, q_hat=q_hat)

    fdp = eval.compute_fdp(E=E, E_hat=E_hat, q=q, q_hat=q_hat)

    if cfg.MONITORING.CALIB_PROC == "jpmorgan":
        best_q, best_q_hat = eval.calibrate(power, fdp, q, q_hat, cutoff=cfg.MONITORING.FDP_CUTOFF)

    elif cfg.MONITORING.CALIB_PROC == "max_f1":
        if cfg.MONITORING.E == "0_1_loss":
            best_q_hat = eval.calibrate_max_f1(
                E=E,
                E_hat=E_hat,
                q_hat=q_hat,
            )
            best_q = q[0]

        elif cfg.MONITORING.E == "brier_score":
            best_q, best_q_hat, _ = eval.calibrate_max_f1_q(
                E=E,
                q=q,
                E_hat=E_hat,
                q_hat=q_hat,
            )
    else:
        raise ValueError("unknown option for calibration procedure")

    print(cfg.MONITORING.CALIB_PROC)
    print("Threshold: ", best_q, "Threshold_hat: ", best_q_hat)

    # scalar
    pfa = eval.compute_pfa(E=E, E_hat=E_hat, q=best_q, q_hat=best_q_hat)
    # scalar
    pfn = eval.compute_pfn(E=E, E_hat=E_hat, q=best_q, q_hat=best_q_hat)

    # get RV
    if cfg.MONITORING.ERROR_DIST == "quantile":
        error_agg = eval.compute_high_error(
            E=E,
            q=best_q,
        )
    elif cfg.MONITORING.ERROR_DIST == "expectation":
        error_agg = E

    false_alarm = eval.compute_false_alarm(E=E, E_hat=E_hat, q=best_q, q_hat=best_q_hat)
    calib_dict["power"] = power
    calib_dict["fdp"] = fdp

    # Hoeffdings bounds on source
    calib_dict["U_source"] = error_agg.mean() + eval.compute_wn(
        n_calib=cfg.MONITORING.CALIB_SIZE, alpha_calib=cfg.MONITORING.ALPHA_SOURCE
    )
    calib_dict["M_source"] = error_agg.mean()
    calib_dict["L_source"] = np.maximum(
        error_agg.mean() - eval.compute_wn(n_calib=cfg.MONITORING.CALIB_SIZE, alpha_calib=cfg.MONITORING.ALPHA_SOURCE),
        0,
    )
    # source part for lower bound on target: E_hat > q_hat & E < q
    calib_dict["L_1"] = false_alarm.mean() + eval.compute_wn(
        n_calib=cfg.MONITORING.CALIB_SIZE, alpha_calib=cfg.MONITORING.ALPHA_PROD_2
    )

    calib_dict["pfa_source"] = pfa
    calib_dict["pfn_source"] = pfn
    calib_dict["q"] = best_q
    calib_dict["q_hat"] = best_q_hat
    calib_dict["mean_error"] = error_01.mean()
    calib_dict["E"] = E
    calib_dict["E_hat"] = E_hat
    calib_dict["ERROR_DIST"] = cfg.MONITORING.ERROR_DIST
    calib_dict["E_cfg"] = cfg.MONITORING.E
    calib_dict["E_HAT_cfg"] = cfg.MONITORING.E_HAT
    calib_dict["cfg"] = cfg

    return calib_dict


def setup_source(model):
    """Set up the baseline source model without adaptation."""
    setattr(model, "reset", lambda: None)
    model.eval()
    return model


def setup_t3a(model, cfg):
    """Set up t3a adaptation."""
    # torch.backends.cudnn.benchmark = True
    t3a_model = t3a.T3A(model, cfg)

    # logger.info(f"model for adaptation: %s", model)
    # logger.info(f"params for adaptation: %s", param_names)
    # logger.info(f"optimizer for adaptation: %s", optimizer)
    return t3a_model
