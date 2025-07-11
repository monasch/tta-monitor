import os

from risk_utils import *

from confseq.predmix import predmix_empbern_lower_cs
from confseq.conjmix_bounded import conjmix_empbern_lower_cs

import torch
import numpy as np


def read_data(path_root, seed, config_name, e_type, cont_calib, severities):

    path = f"{path_root}/{seed}/saved/{config_name}"

    if "min_proto_dist" in path:
        e_hat_type = "min_proto_dist"
    elif "energy" in path:
        e_hat_type = "energy"
    else:
        if "lame" in path:
            e_hat_type = "probs_error_max_lame"
        else:
            e_hat_type = "probs_error_max"

    calib = torch.load(os.path.join(path, "calib.pt"))
    q = calib["q"]
    q_hat = calib["q_hat"]

    imagenet_grad = load_corruptions(os.path.join(path, "gaussian_noise"), severities=severities)

    if e_hat_type == "probs_error_max":
        imagenet_grad = add_computed_category(imagenet_grad, e_hat_type, compute_probs_error_max_batch, ["output"])
        imagenet_grad = add_computed_category(
            imagenet_grad, f"{e_hat_type}_std", compute_probs_error_max_std_batch, ["output"]
        )

    elif e_hat_type == "probs_error_max_lame":
        imagenet_grad = add_computed_category(
            imagenet_grad, e_hat_type, compute_probs_error_max_batch_lame, ["output"]
        )
        imagenet_grad = add_computed_category(
            imagenet_grad, f"{e_hat_type}_std", compute_probs_error_max_std_batch_lame, ["output"]
        )

    elif e_hat_type == "min_proto_dist":
        imagenet_grad = add_computed_category(
            imagenet_grad, e_hat_type, compute_min_proto_dist_batch, [f"{e_hat_type}_raw"]
        )
        imagenet_grad = add_computed_category(
            imagenet_grad, f"{e_hat_type}_std", compute_min_proto_dist_std_batch, [f"{e_hat_type}_raw"]
        )

    if e_hat_type == "energy":
        imagenet_grad = add_computed_category(imagenet_grad, e_hat_type, compute_energy_score_batch, ["output"])
        imagenet_grad = add_computed_category(
            imagenet_grad, f"{e_hat_type}_std", compute_energy_score_std_batch, ["output"]
        )

    if e_type == "0_1_loss":
        imagenet_grad = add_computed_category(
            imagenet_grad, e_type, compute_0_1_loss, ["output", "labels"]
        )  # mean per batch
    elif e_type == "Brier":
        imagenet_grad = add_computed_category(
            imagenet_grad, e_type, compute_brier_score, ["output", "labels"]
        )  # mean per batch

    imagenet_grad = add_computed_category(
        imagenet_grad, "positive_rate_true", compute_positive_rate, ["output", "labels"], [q, e_type]
    )

    if e_hat_type == "probs_error_max_lame":
        imagenet_grad = add_computed_category(imagenet_grad, "ece", compute_ece_lame, ["output", "labels"])
    else:
        imagenet_grad = add_computed_category(imagenet_grad, "ece", compute_ece, ["output", "labels"])

    if e_hat_type == "min_proto_dist":
        if cont_calib:
            imagenet_grad = add_computed_category(
                imagenet_grad,
                "positive_rate",
                compute_positive_rate,
                [f"{e_hat_type}_raw", "labels", "qhat"],
                [e_hat_type],
            )
            if e_type == "0_1_loss":
                imagenet_grad = add_computed_category(
                    imagenet_grad,
                    "q",
                    q_for_01_loss,
                    ["qhat"],
                )
            elif e_type == "Brier":
                imagenet_grad = add_computed_category(imagenet_grad, "q", q_for_brier_loss, ["qhat"], [q])
            imagenet_grad = add_computed_category(
                imagenet_grad,
                "pfn",
                compute_pf_min_proto_dist,
                [f"{e_hat_type}_raw", "output", "labels", "q", "qhat"],
                [e_type, e_hat_type, "pfn"],
            )
            imagenet_grad = add_computed_category(
                imagenet_grad,
                "pfa",
                compute_pf_min_proto_dist,
                [f"{e_hat_type}_raw", "output", "labels", "q", "qhat"],
                [e_type, e_hat_type, "pfa"],
            )
        else:
            imagenet_grad = add_computed_category(
                imagenet_grad,
                "positive_rate",
                compute_positive_rate,
                [f"{e_hat_type}_raw", "labels"],
                [q_hat, e_hat_type],
            )
            imagenet_grad = add_computed_category(
                imagenet_grad,
                "pfn",
                compute_pf_min_proto_dist,
                [f"{e_hat_type}_raw", "output", "labels"],
                [q, q_hat, e_type, e_hat_type, "pfn"],
            )
            imagenet_grad = add_computed_category(
                imagenet_grad,
                "pfa",
                compute_pf_min_proto_dist,
                [f"{e_hat_type}_raw", "output", "labels"],
                [q, q_hat, e_type, e_hat_type, "pfa"],
            )

    else:
        if cont_calib:
            imagenet_grad = add_computed_category(
                imagenet_grad, "positive_rate", compute_positive_rate, ["output", "labels", "qhat"], [e_hat_type]
            )
            if e_type == "0_1_loss":
                imagenet_grad = add_computed_category(
                    imagenet_grad,
                    "q",
                    q_for_01_loss,
                    ["qhat"],
                )
            elif e_type == "Brier":
                imagenet_grad = add_computed_category(imagenet_grad, "q", q_for_brier_loss, ["qhat"], [q])
            imagenet_grad = add_computed_category(
                imagenet_grad, "pfn", compute_pfn, ["output", "labels", "q", "qhat"], [e_type, e_hat_type]
            )
            imagenet_grad = add_computed_category(
                imagenet_grad, "pfa", compute_pfa, ["output", "labels", "q", "qhat"], [e_type, e_hat_type]
            )
        else:
            imagenet_grad = add_computed_category(
                imagenet_grad, "positive_rate", compute_positive_rate, ["output", "labels"], [q_hat, e_hat_type]
            )
            imagenet_grad = add_computed_category(
                imagenet_grad, "pfn", compute_pfn, ["output", "labels"], [q, q_hat, e_type, e_hat_type]
            )
            imagenet_grad = add_computed_category(
                imagenet_grad, "pfa", compute_pfa, ["output", "labels"], [q, q_hat, e_type, e_hat_type]
            )

    return calib, imagenet_grad


def compute_quantities(
    imagenet_grad,
    calib,
    e_type,
    severities,
    eps_tol,
    alpha_prod_1,
    cs_type,
    e_hat_type,
):

    r0 = calib["mean_error"]
    L_1 = calib["L_1"].numpy()
    pfa0 = calib["pfa_source"]

    if e_hat_type in imagenet_grad.keys():
        E_hat_arr = concat_all(imagenet_grad, e_hat_type, severities).cpu().numpy()
        E_hat_std_arr = concat_all(imagenet_grad, f"{e_hat_type}_std", severities).cpu().numpy()
    else:
        E_hat_arr = None
        E_hat_std_arr = None

    true_error_ = concat_all(imagenet_grad, e_type, severities).cpu().numpy()
    true_error = running_average_cumulative(true_error_)
    t = np.arange(len(true_error))
    U_0 = r0 + eps_tol

    positive_rate_unsup = concat_all(imagenet_grad, "positive_rate", severities).cpu().numpy()
    if cs_type == "predmix":
        L_2_unsup = predmix_empbern_lower_cs(x=positive_rate_unsup, alpha=alpha_prod_1)
    elif cs_type == "conjmix":
        T_OPT_RATIO = 0.25
        T_OPT = int(len(true_error) * T_OPT_RATIO)
        v_opt = compute_v_opt(
            positive_rate_unsup,
            T_OPT,
        )
        L_2_unsup = conjmix_empbern_lower_cs(x=positive_rate_unsup, alpha=alpha_prod_1, v_opt=v_opt)
    L_unsup = np.maximum(L_2_unsup - L_1, np.zeros_like(L_1))

    pfa = concat_all(imagenet_grad, "pfa", severities).cpu().numpy()
    pfa = running_average_cumulative(pfa)

    pfn = concat_all(imagenet_grad, "pfn", severities).cpu().numpy()
    pfn = running_average_cumulative(pfn)
    assumpt1 = pfn + pfa0 - pfa

    return true_error, t, U_0, L_unsup, assumpt1, E_hat_arr, E_hat_std_arr
