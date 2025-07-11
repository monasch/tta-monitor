import os

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score

from collections import defaultdict

# True will compute the mean, false will unroll the batch
# BATCH_SETTING = False
BATCH_SETTING = True


def load_data(root_path, severity):
    """
    Loads .pt tensor files from a directory structure and organizes them into a hierarchical dictionary.

    Parameters:
        root_path (str): The root directory containing year-wise subdirectories with tensor files.
        severity (str or int): The severity level to organize the data.

    Returns:
        dict: {severity -> {category -> {year -> {object_index -> tensor}}}}, where:
              - severity is the highest-level key.
              - category (e.g., 'labels') is derived from the filename.
              - year is extracted from the subdirectory names.
              - object_index represents different objects (e.g., 0, 1, 2, ...).
    """
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))  # Add extra depth for object index

    for year in sorted(os.listdir(root_path)):  # e.g., "11"
        year_path = os.path.join(root_path, year)
        if not os.path.isdir(year_path):
            continue

        for subdir in sorted(os.listdir(year_path)):  # e.g., "5"
            subdir_path = os.path.join(year_path, subdir)
            if not os.path.isdir(subdir_path):
                continue

            for file in sorted(os.listdir(subdir_path)):
                if file.endswith(".pt"):
                    file_path = os.path.join(subdir_path, file)
                    filename = file.replace("1None_", "")

                    # Find the last underscore before ".pt"
                    last_underscore = filename.rfind("_")

                    if last_underscore == -1:
                        continue  # Skip malformed files

                    category = filename[:last_underscore]  # Everything before last "_"
                    object_index = filename[last_underscore + 1 :].replace(".pt", "")  # Everything after last "_"

                    # Load the tensor
                    tensor = torch.load(file_path, map_location="cpu")

                    # Store in dictionary
                    data[f"{severity}"][category][year][object_index] = tensor

    return data


def load_corruptions(root_path, corruptions="gaussian_noise", severities=["1", "2", "3", "4", "5"]):
    """
    Loads .pt tensor files from a corruption-based directory structure, organized by severity level.

    Parameters:
        root_path (str): The path to the corruption folder (e.g. containing severities 1, 2, 3, ...).

    Returns:
        dict: {severity -> {category -> {object_index -> tensor}}}
    """
    data = defaultdict(lambda: defaultdict(dict))  # severity -> category -> object_index

    for severity in severities:
        severity_path = os.path.join(root_path, severity)
        if not os.path.isdir(severity_path):
            continue

        for file in sorted(os.listdir(severity_path)):
            if file.endswith(".pt"):
                file_path = os.path.join(severity_path, file)
                filename = file.replace("1None_", "")

                # Parse category and index
                if "_" not in filename:
                    continue
                category, idx = filename.rsplit("_", 1)
                object_index = int(idx.replace(".pt", ""))

                tensor = torch.load(file_path, map_location="cpu")
                data[category][severity][object_index] = tensor

    return data


def add_computed_category(
    data,
    new_key,
    func,
    input_keys,
    params=[],
):
    """
    Adds a new category to the hierarchical data dictionary by applying a function to existing categories.

    Parameters:
        data (dict): The original data dictionary
                     {category -> {year -> {object_index -> tensor}}}.
        new_key (str): The name of the new category to be added.
        func (callable): A function that takes tensors as input and computes the new category.
        input_keys (list): List of category names to pass to the function.

    Returns:
        dict: Updated data dictionary with the new category.
    """
    updated_data = {**data}  # Copy to avoid modifying the original dictionary
    updated_data[new_key] = defaultdict(dict)  # Initialize new category at year level

    for year in data[input_keys[0]]:  # Iterate over years (assuming all input keys exist for each year)
        for obj_idx in data[input_keys[0]][year]:  # Iterate over object indices
            try:
                # Extract input tensors for the given year and object index
                inputs = [data[key][year][obj_idx] for key in input_keys]

                # Compute the new category
                updated_data[new_key][year][obj_idx] = func(*inputs, *params)
            except KeyError:
                print(f"Skipping year {year}, object {obj_idx} due to missing keys in {input_keys}")

    return updated_data


def q_for_01_loss(dummy_name):
    return 0.5


def q_for_brier_loss(dummy_name, q):
    return q.item()


def concat_all(data, key, years):
    """
    Concatenates all tensors across years and object indices for a given key.

    Parameters:
        data (dict): Nested dictionary containing years and object indices.
        key (str): The specific category to extract (e.g., "probs_error_true").
        years (list): List of years to iterate over.

    Returns:
        torch.Tensor: Concatenated tensor across all years and object indices.
    """
    return torch.cat(
        [
            data[key][year][obj_idx]
            for year in years
            for obj_idx in sorted(data[key][year])  # Iterate over object indices
        ]
    ).detach()


def compute_power(E, E_hat, q, q_hat):
    """
    Computes the statistical power for all combinations of q and q_hat.

    Parameters:
        q (torch.Tensor): Empirical quantiles of true errors, shape (M,).
        q_hat (torch.Tensor): Empirical quantiles of estimated errors, shape (K,).
        r_hat (torch.Tensor): Estimated errors, shape (N,).
        E (torch.Tensor): True errors, shape (N,).

    Returns:
        torch.Tensor: Power values, shape (M, K), where M is the number of q values and K is the number of q_hat values.
    """
    q = q.view(-1, 1, 1)  # Shape (M, 1, 1)
    q_hat = q_hat.view(1, -1, 1)  # Shape (1, K, 1)

    S = (E_hat > q_hat).float()  # Shape (1, K, N)
    true_high_error = (E > q).float()  # Shape (M, 1, N) due to broadcasting

    numerator = torch.sum(S * true_high_error, dim=2)  # Sum over samples (N)
    denominator = torch.sum(true_high_error, dim=2)
    power = numerator / (denominator + 0)

    return power


def compute_fdp(E, E_hat, q, q_hat):
    """
    Computes the false discovery proportion (FDP) for all combinations of q and q_hat.

    Parameters:
        q (torch.Tensor): Empirical quantiles of true errors, shape (M,).
        q_hat (torch.Tensor): Empirical quantiles of estimated errors, shape (K,).
        r_hat (torch.Tensor): Estimated errors, shape (N,).
        E (torch.Tensor): True errors, shape (N,).

    Returns:
        torch.Tensor: FDP values, shape (M, K), where M is the number of q values and K is the number of q_hat values.
    """
    q = q.view(-1, 1, 1)  # Shape (M, 1, 1)
    q_hat = q_hat.view(1, -1, 1)  # Shape (1, K, 1)

    S = (E_hat > q_hat).float()  # Shape (1, K, N)
    false_high_error = (E <= q).float()  # Shape (M, 1, N) due to broadcasting

    numerator = torch.sum(S * false_high_error, dim=2)  # Sum over samples (N)
    denominator = torch.sum(S, dim=2)

    fdp = numerator / (denominator + 0)

    return fdp


def calibrate(power, fdp, q, q_hat, cutoff=0.2):
    mask = fdp < cutoff  # Boolean mask for valid (q, q_hat) pairs

    # Select power values where fdp < cutoff
    valid_powers = power * mask

    # Find index of max power
    max_idx = torch.argmax(valid_powers)

    num_cols = valid_powers.shape[1]
    row_idx = max_idx // num_cols  # Integer division gives row
    col_idx = max_idx % num_cols

    best_q = q[row_idx]
    best_q_hat = q_hat[col_idx]

    return best_q, best_q_hat


def compute_0_1_loss(logits, labels, mean_red=BATCH_SETTING):
    preds = torch.argmax(logits, dim=-1)
    errors = (preds != labels).float()
    if mean_red:
        errors.mean().unsqueeze(0)
    else:
        return errors


def compute_probs_error_max(logits):

    # Convert logits to probabilities using softmax
    probs = F.softmax(logits, dim=-1)

    # Get the true class probabilities
    probs_error = 1 - torch.max(probs, dim=-1).values

    # Compute 1 - p(y)
    return probs_error


def compute_top_2_diff(logits):
    probs = F.softmax(logits, dim=-1)
    top_probs, _ = torch.topk(probs, 2, dim=-1)
    uncertainty = -(top_probs[:, 0] - top_probs[:, 1]) / (top_probs[:, 1] + 1e-6)
    return uncertainty


def compute_probs_error_max_lame(probs):

    # Get the true class probabilities
    probs_error = 1 - torch.max(probs, dim=-1).values

    # Compute 1 - p(y)
    return probs_error


def compute_energy_score(logits, temperature=1.0):
    energy = -temperature * torch.logsumexp(logits / temperature, dim=-1)
    return energy


def compute_probs_error_max_batch(logits, mean_red=BATCH_SETTING):

    # Convert logits to probabilities using softmax
    probs = F.softmax(logits, dim=-1)

    # Get the true class probabilities
    probs_error = 1 - torch.max(probs, dim=-1).values

    # Compute 1 - p(y)
    if mean_red:
        return probs_error.mean().unsqueeze(0)
    else:
        return probs_error


def compute_yhat(logits, mean_red=BATCH_SETTING):

    preds = torch.argmax(logits, dim=-1)

    return preds


def compute_probs_error_max_std_batch(logits, mean_red=BATCH_SETTING):

    # Convert logits to probabilities using softmax
    probs = F.softmax(logits, dim=-1)

    # Get the true class probabilities
    probs_error = 1 - torch.max(probs, dim=-1).values

    # Compute 1 - p(y)
    if mean_red:
        return probs_error.std().unsqueeze(0)
    else:
        return probs_error


def compute_probs_error_max_batch_lame(probs, mean_red=BATCH_SETTING):

    # Get the true class probabilities
    probs_error = 1 - torch.max(probs, dim=-1).values

    # Compute 1 - p(y)
    if mean_red:
        return probs_error.mean().unsqueeze(0)
    else:
        return probs_error


def compute_probs_error_max_std_batch_lame(probs, mean_red=BATCH_SETTING):

    # Get the true class probabilities
    probs_error = 1 - torch.max(probs, dim=-1).values

    # Compute 1 - p(y)
    if mean_red:
        return probs_error.std().unsqueeze(0)
    else:
        return probs_error


def compute_energy_score_batch(logits, temperature=1.0, mean_red=BATCH_SETTING):
    energy = -temperature * torch.logsumexp(logits / temperature, dim=-1)
    if mean_red:
        return energy.mean().unsqueeze(0)
    else:
        return energy


def compute_energy_score_std_batch(logits, temperature=1.0, mean_red=BATCH_SETTING):
    energy = -temperature * torch.logsumexp(logits / temperature, dim=-1)
    if mean_red:
        return energy.std().unsqueeze(0)
    else:
        return energy


def compute_top_2_diff_batch(logits, mean_red=BATCH_SETTING):
    probs = F.softmax(logits, dim=-1)
    # Get the top two probabilities
    top_probs, _ = torch.topk(probs, 2, dim=-1)
    MSP = top_probs[:, 0]
    MSP2 = top_probs[:, 1]
    uncertainty = -(MSP - MSP2) / (MSP2 + 1e-6)
    if mean_red:
        return uncertainty.mean().unsqueeze(0)
    else:
        return uncertainty


def compute_top_2_diff_batch_std(logits, mean_red=BATCH_SETTING):
    probs = F.softmax(logits, dim=-1)
    top_probs, _ = torch.topk(probs, 2, dim=-1)
    MSP = top_probs[:, 0]
    MSP2 = top_probs[:, 1]
    uncertainty = -(MSP - MSP2) / (MSP2 + 1e-6)
    if mean_red:
        return uncertainty.std().unsqueeze(0)
    else:
        return uncertainty


def compute_min_proto_dist_batch(min_proto_dist, mean_red=BATCH_SETTING):
    if mean_red:
        return min_proto_dist.mean().unsqueeze(0)
    else:
        return min_proto_dist


def compute_min_proto_dist_std_batch(min_proto_dist, mean_red=BATCH_SETTING):
    if mean_red:
        return min_proto_dist.std().unsqueeze(0)
    else:
        return min_proto_dist


def compute_positive_rate(logits, labels, q, error_type="0_1_loss", mean_red=BATCH_SETTING):

    assert error_type in [
        "0_1_loss",
        "probs_error_true",
        "probs_error_max",
        "Brier",
        "energy",
        "probs_error_max_lame",
        "min_proto_dist",
        "top_2_diff",
    ]

    if error_type == "0_1_loss":
        E = compute_0_1_loss(logits, labels, mean_red=False)
    elif error_type == "probs_error_true":
        E = compute_probs_error_true(
            logits,
            labels,
        )
    elif error_type == "probs_error_max":
        E = compute_probs_error_max(
            logits,
        )
    elif error_type == "probs_error_max_lame":
        E = compute_probs_error_max_lame(logits)  # logits are actually probs for lame
    elif error_type == "energy":
        E = compute_energy_score(logits)
    elif error_type == "Brier":
        E = compute_brier_score(logits, labels, mean_red=False)
    elif error_type == "min_proto_dist":
        E = logits  # logits are actually min proto dist for min proto dist
    elif error_type == "top_2_diff":
        E = compute_top_2_diff(
            logits,
        )
    # Create mask for conditions‚
    assert E.shape == labels.shape
    mask = E > q

    # Compute share of valid samples
    if mean_red:
        return mask.float().mean().unsqueeze(0)
    else:
        return mask.float()


def compute_probs_error_true(logits, labels):
    """
    Computes 1 - the true class probability.

    Parameters:
        logits (torch.Tensor): Logits of shape (N, C), where N is the number of samples and C is the number of classes.
        labels (torch.Tensor): True class indices of shape (N,).

    Returns:
        torch.Tensor: A tensor of shape (N,) representing 1 - p(y) for each sample.
    """

    # Convert logits to probabilities using softmax
    probs = F.softmax(logits, dim=-1)

    # if dtype is not int64, convert to int64
    if labels.dtype != torch.int64:
        labels = labels.to(torch.int64)
    # print(labels.dtype)

    # Get the true class probabilities
    true_class_probs = probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    # Compute 1 - p(y)
    return 1 - true_class_probs


def compute_pfa(logits, labels, q, q_hat, loss_type="0_1_loss", e_hat_type="probs_error_max", mean_red=BATCH_SETTING):
    """
    Computes the share of samples where r_hat > q_hat and E < q.

    Parameters:
        q (float): Threshold for true errors.
        q_hat (float): Threshold for estimated errors.

    Returns:
        float: Share of samples satisfying the condition.
    """
    assert loss_type in ["0_1_loss", "probs_error_true", "Brier"]
    assert e_hat_type in ["probs_error_max", "energy", "probs_error_max_lame", "min_proto_dist", "top_2_diff"]

    if e_hat_type == "probs_error_max":
        E_hat = compute_probs_error_max(logits)
    elif e_hat_type == "energy":
        E_hat = compute_energy_score(logits)
    elif e_hat_type == "probs_error_max_lame":
        E_hat = compute_probs_error_max_lame(logits)  # logits are actually probs for lame
    elif e_hat_type == "min_proto_dist":
        E_hat = logits  # logits are actually min proto dist for min proto dist
    elif e_hat_type == "top_2_diff":
        E_hat = compute_top_2_diff(logits)

    if loss_type == "0_1_loss":
        E = compute_0_1_loss(logits, labels, mean_red=False)
    elif loss_type == "probs_error_true":
        E = compute_probs_error_true(logits, labels, mean_red=False)
    elif loss_type == "Brier":
        E = compute_brier_score(logits, labels, mean_red=False)

    assert E_hat.shape == E.shape

    # Create mask for conditions
    mask = (E_hat > q_hat) & (E <= q)

    # Compute share of valid samples
    if mean_red:
        return mask.float().mean().unsqueeze(0)
    else:
        return mask


def compute_auroc(logits, labels, loss_type="0_1_loss", e_hat_type="probs_error_max", mean_red=BATCH_SETTING):
    """
    Computes the share of samples where r_hat > q_hat and E < q.

    Parameters:
        q (float): Threshold for true errors.
        q_hat (float): Threshold for estimated errors.

    Returns:
        float: Share of samples satisfying the condition.
    """
    assert loss_type == "0_1_loss"
    assert e_hat_type in ["probs_error_max", "energy"]
    assert mean_red

    if e_hat_type == "probs_error_max":
        E_hat = compute_probs_error_max(logits)
    elif e_hat_type == "energy":
        E_hat = compute_energy_score(logits)

    if loss_type == "0_1_loss":
        E = compute_0_1_loss(logits, labels, mean_red=False)
    else:
        raise ValueError(f"Invalid loss type: {loss_type}")
    assert E_hat.shape == E.shape

    E = E.detach().cpu()
    E_hat = E_hat.detach().cpu()

    auroc = roc_auc_score(E, E_hat)

    return torch.tensor(auroc).unsqueeze(0)


def compute_ece(logits, labels, mean_red=BATCH_SETTING):
    """
    Calculate Expected Calibration Error

    Args:
        confidences: List of confidence scores (float)
        predictions: List of predicted classes (int)
        true_labels: List of true labels (int)
        num_bins: Number of bins for confidence scores

    Returns:
        ece: Expected Calibration Error (as a fraction between 0 and 1)
    """
    assert mean_red

    predictions = torch.argmax(logits, dim=-1).detach().cpu().numpy()
    probs = F.softmax(logits, dim=-1).detach().cpu().numpy()
    confidences = probs.max(axis=-1)
    true_labels = labels.detach().cpu().numpy()

    num_bins = 15
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    # bin_lowers = bin_boundaries[:-1]
    # bin_uppers = bin_boundaries[1:]

    # Initialize variables to store calibration metrics
    accuracies = np.zeros(num_bins)
    confidences_in_bins = np.zeros(num_bins)
    bin_counts = np.zeros(num_bins)

    # Assign predictions to bins
    for i in range(len(confidences)):
        confidence = confidences[i]
        prediction = predictions[i]
        true_label = true_labels[i]

        # Find the appropriate bin
        bin_index = np.digitize(confidence, bin_boundaries) - 1
        if bin_index >= num_bins:  # Handle edge case of confidence = 1
            bin_index = num_bins - 1

        # Update bin statistics
        bin_counts[bin_index] += 1
        accuracies[bin_index] += prediction == true_label
        confidences_in_bins[bin_index] += confidence

    # Calculate average accuracy and confidence for each bin
    for i in range(num_bins):
        if bin_counts[i] > 0:
            accuracies[i] /= bin_counts[i]
            confidences_in_bins[i] /= bin_counts[i]

    # Calculate expected calibration error
    ece = 0
    total_samples = sum(bin_counts)
    for i in range(num_bins):
        if bin_counts[i] > 0:
            # Weight by the fraction of samples in the bin
            weight = bin_counts[i] / total_samples
            ece += weight * np.abs(accuracies[i] - confidences_in_bins[i])

    return torch.tensor(ece).unsqueeze(0)


def compute_ece_lame(probs, labels, mean_red=BATCH_SETTING):
    """
    Calculate Expected Calibration Error

    Args:
        confidences: List of confidence scores (float)
        predictions: List of predicted classes (int)
        true_labels: List of true labels (int)
        num_bins: Number of bins for confidence scores

    Returns:
        ece: Expected Calibration Error (as a fraction between 0 and 1)
    """
    assert mean_red

    predictions = torch.argmax(probs, dim=-1).detach().cpu().numpy()
    probs = probs.detach().cpu().numpy()
    confidences = probs.max(axis=-1)
    true_labels = labels.detach().cpu().numpy()

    num_bins = 15
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    # bin_lowers = bin_boundaries[:-1]
    # bin_uppers = bin_boundaries[1:]

    # Initialize variables to store calibration metrics
    accuracies = np.zeros(num_bins)
    confidences_in_bins = np.zeros(num_bins)
    bin_counts = np.zeros(num_bins)

    # Assign predictions to bins
    for i in range(len(confidences)):
        confidence = confidences[i]
        prediction = predictions[i]
        true_label = true_labels[i]

        # Find the appropriate bin
        bin_index = np.digitize(confidence, bin_boundaries) - 1
        if bin_index >= num_bins:  # Handle edge case of confidence = 1
            bin_index = num_bins - 1

        # Update bin statistics
        bin_counts[bin_index] += 1
        accuracies[bin_index] += prediction == true_label
        confidences_in_bins[bin_index] += confidence

    # Calculate average accuracy and confidence for each bin
    for i in range(num_bins):
        if bin_counts[i] > 0:
            accuracies[i] /= bin_counts[i]
            confidences_in_bins[i] /= bin_counts[i]

    # Calculate expected calibration error
    ece = 0
    total_samples = sum(bin_counts)
    for i in range(num_bins):
        if bin_counts[i] > 0:
            # Weight by the fraction of samples in the bin
            weight = bin_counts[i] / total_samples
            ece += weight * np.abs(accuracies[i] - confidences_in_bins[i])

    return torch.tensor(ece).unsqueeze(0)


def compute_pfn(logits, labels, q, q_hat, loss_type="0_1_loss", e_hat_type="probs_error_max", mean_red=BATCH_SETTING):
    """
    Computes the share of samples where E_hat <= q_hat and E > q.

    Parameters:
        q (float): Threshold for true errors.
        q_hat (float): Threshold for estimated errors.

    Returns:
        float: Share of samples satisfying the condition.
    """
    assert loss_type in ["0_1_loss", "probs_error_true", "Brier"]
    assert e_hat_type in ["probs_error_max", "energy", "probs_error_max_lame", "min_proto_dist", "top_2_diff"]

    if e_hat_type == "probs_error_max":
        E_hat = compute_probs_error_max(logits)
    elif e_hat_type == "energy":
        E_hat = compute_energy_score(logits)
    elif e_hat_type == "probs_error_max_lame":
        E_hat = compute_probs_error_max_lame(logits)  # logits are actually probs for lame
    elif e_hat_type == "min_proto_dist":
        E_hat = logits  # logits are actually min proto dist for min proto dist
    elif e_hat_type == "top_2_diff":
        E_hat = compute_top_2_diff(logits)

    if loss_type == "0_1_loss":
        E = compute_0_1_loss(logits, labels, mean_red=False)
    elif loss_type == "probs_error_true":
        E = compute_probs_error_true(logits, labels, mean_red=False)
    elif loss_type == "Brier":
        E = compute_brier_score(logits, labels, mean_red=False)

    assert E_hat.shape == E.shape

    # Create mask for conditions
    mask = (E_hat <= q_hat) & (E > q)

    # Compute share of valid samples
    if mean_red:
        return mask.float().mean().unsqueeze(0)
    else:
        return mask


def compute_wn(n_calib, alpha_calib):
    return (np.log(2) - np.log(alpha_calib)) / (2 * n_calib)


def compute_high_error(E, q, mean_red=BATCH_SETTING):
    """
    Computes the share of samples where r_hat > q_hat and E < q.

    Parameters:
        q (float): Threshold for true errors.
        E (torch.Tensor): True errors, shape (N,).

    Returns:
        float: Share of samples satisfying the condition.
    """
    mask = E > q

    if mean_red:
        return mask.float().mean().unsqueeze(0)
    else:
        return mask


def compute_entropy(logits):
    """
    Computes the entropy of the predictive distribution using post_means as weights.

    Parameters:
        features (torch.Tensor): Feature vectors of shape (N, D), where N is the number of samples and D is feature size.
        post_means (torch.Tensor): Class mean weight vectors of shape (C, D), where C is the number of classes.

    Returns:
        torch.Tensor: A tensor of shape (N,) representing the entropy for each sample.
    """

    # Convert logits to probabilities using softmax
    probs = F.softmax(logits, dim=-1)

    # Compute entropy: -sum(p * log(p)) along class dimension
    entropy = -(probs * probs.log()).sum(dim=-1)

    return entropy  # Shape: (N,)


def compute_0_1_loss(logits, labels, mean_red=BATCH_SETTING):
    preds = torch.argmax(logits, dim=-1)
    errors = (preds != labels).float()
    if mean_red:
        return errors.mean().unsqueeze(0)
    else:
        return errors


def running_average_cumulative(x):
    """
    Computes the cumulative moving average.

    Parameters:
        x (torch.Tensor): Input tensor of shape (N,).

    Returns:
        torch.Tensor: Tensor of shape (N,) with cumulative moving averages.
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    return torch.cumsum(x, dim=0) / torch.arange(1, len(x) + 1, dtype=torch.float)


def compute_brier_score(logits: torch.Tensor, labels: torch.Tensor, mean_red: bool = BATCH_SETTING) -> torch.Tensor:
    """
    Computes the Brier score for multi-class classification from logits and labels.

    Parameters:
        logits (torch.Tensor): Logits of shape (N, C), where N is number of samples, C is number of classes.
        labels (torch.Tensor): True class indices of shape (N,).
        mean_red (bool): If True, returns the mean Brier score. Otherwise, returns per-sample scores.

    Returns:
        torch.Tensor: A tensor of shape (N,) if mean_red=False, or shape (1,) if mean_red=True.
    """
    # Convert logits to probabilities
    probs = F.softmax(logits, dim=-1)

    # One-hot encode labels
    one_hot = F.one_hot(labels.to(torch.int64), num_classes=logits.shape[1]).to(dtype=probs.dtype)

    # Compute Brier score: sum of squared differences between predicted probs and one-hot labels
    brier_scores = 0.5 * ((probs - one_hot) ** 2).sum(dim=1)

    return brier_scores.mean().unsqueeze(0) if mean_red else brier_scores


def compute_pf_min_proto_dist(
    probs,
    logits,
    labels,
    q,
    q_hat,
    loss_type="0_1_loss",
    e_hat_type="min_proto_dist",
    pf_type="pfa",
    mean_red=BATCH_SETTING,
):
    """
    Computes the share of samples where r_hat > q_hat and E < q.

    Parameters:
        q (float): Threshold for true errors.
        q_hat (float): Threshold for estimated errors.

    Returns:
        float: Share of samples satisfying the condition.
    """
    assert loss_type in [
        "0_1_loss",
    ]
    assert e_hat_type in [
        "min_proto_dist",
    ]

    E = compute_0_1_loss(logits, labels, mean_red=False)

    assert probs.shape == E.shape

    # Create mask for conditions
    if pf_type == "pfa":
        mask = (probs > q_hat) & (E <= q)
    elif pf_type == "pfn":
        mask = (probs <= q_hat) & (E > q)
    else:
        raise ValueError(f"Invalid pf_type: {pf_type}")

    # Compute share of valid samples
    if mean_red:
        return mask.float().mean().unsqueeze(0)
    else:
        return mask


def compute_v_opt(x, t_opt):
    x = np.array(x)
    t = np.arange(1, len(x) + 1)
    S_t = np.cumsum(x)
    mu_hat_t = S_t / t
    mu_hat_tminus1 = np.append(1 / 2, mu_hat_t[0 : (len(mu_hat_t) - 1)])
    V_t = np.cumsum(np.power(x - mu_hat_tminus1, 2))
    v_opt = V_t[t_opt] * t_opt
    return v_opt
