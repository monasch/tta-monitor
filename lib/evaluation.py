import torch
import numpy as np
from copy import deepcopy

from typing import Dict, List, Tuple
from sklearn.metrics import f1_score
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
import time

from lib.methods.vmfwe import vMFWE
from lib.methods import tent as tent
from lib.methods import sar as sar
from lib.methods import shot as shot
from lib.methods import t3a as t3a
from lib.methods import lame as lame
from lib.methods import cotta as cotta

# from lib.utils import set_seed


def pytorch_evaluate(
    net: nn.Module,
    data_loader: data.DataLoader,
    fetch_keys: List,
    x_shape: Tuple = None,
    output_shapes: Dict = None,
    to_tensor: bool = False,
    verbose=False,
) -> Tuple:

    if output_shapes is not None:
        for key in fetch_keys:
            assert key in output_shapes

    # Fetching inference outputs as numpy arrays
    batch_size = data_loader.batch_size
    num_samples = len(data_loader.dataset)
    batch_count = int(np.ceil(num_samples / batch_size))
    fetches_dict = {}
    fetches = []
    for key in fetch_keys:
        fetches_dict[key] = []

    net.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for batch_idx, (inputs, targets) in tqdm(enumerate(data_loader)) if verbose else enumerate(data_loader):
        if x_shape is not None:
            inputs = inputs.reshape(x_shape)
        inputs, targets = inputs.to(device), targets.to(device)
        outputs_dict = net(inputs)
        for key in fetch_keys:
            fetches_dict[key].append(outputs_dict[key].data.cpu().detach().numpy())

    # stack variables together
    for key in fetch_keys:
        fetch = np.vstack(fetches_dict[key])
        if output_shapes is not None:
            fetch = fetch.reshape(output_shapes[key])
        if to_tensor:
            fetch = torch.as_tensor(fetch, device=torch.device(device))
        fetches.append(fetch)

    assert batch_idx + 1 == batch_count
    assert fetches[0].shape[0] == num_samples

    return tuple(fetches)


def get_accuracy(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device = None,
    save=None,
    calib_data=None,
    calibration=False,
    q_value=None,
    calibration_proc="jpmorgan",
    cutoff_fdp=0.2,
    cutoff_fdp_cont_calib_delta=0.1,
    calib_data_E_hat=None,
    calib_data_q_hat=None,
    loss_type=None,
    t_counter=0.0,
    e_hat_type=None,
    error_dist_type=None,
    source_model=False,
    q_hat_min=0.001,
    q_hat_max=0.99,
    q_hat_step=0.001,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    correct = 0.0
    n_samples = 0.0
    execution_times = []
    output_list = []
    label_list = []

    metrics_dict = {
        "correct": 0.0,
        "brier": 0.0,
        "n": 0.0,
        "auroc": 0.0,
    }

    with torch.no_grad():
        d_ll = {}
        # pdb.set_trace()
        for i, data in enumerate(data_loader):
            t_counter += 1
            imgs, labels = data[0], data[1]
            labels = labels.squeeze()
            start_time = time.time()
            if "min_proto_dist" in e_hat_type:
                if isinstance(imgs, list):
                    output, min_proto_dist = model([img.to(device) for img in imgs], return_uncertainty=True)
                elif isinstance(imgs, tuple):
                    output, min_proto_dist = model(imgs, return_uncertainty=True)
                else:
                    output, min_proto_dist = model(imgs.to(device), return_uncertainty=True)
            else:
                if isinstance(imgs, list):
                    output = model([img.to(device) for img in imgs])
                elif isinstance(imgs, tuple):
                    output = model(imgs)
                else:
                    output = model(imgs.to(device))
            end_time = time.time()
            execution_times.append(end_time - start_time)

            predictions = output.argmax(1)
            correct += (predictions == labels.to(device)).float().sum()

            if calibration:
                q_hat, pfa, pfn, probs_error_hat = calibrate_model(
                    model,
                    calib_data,
                    q_value=q_value,
                    device=device,
                    calibration_proc=calibration_proc,
                    cutoff_fdp=cutoff_fdp,
                    cutoff_fdp_cont_calib_delta=cutoff_fdp_cont_calib_delta,
                    calib_data_E_hat=calib_data_E_hat,
                    calib_data_q_hat=calib_data_q_hat,
                    loss_type=loss_type,
                    t=t_counter,
                    test_outputs=output,
                    test_labels=labels.to(device),
                    e_hat_type=e_hat_type,
                    error_dist_type=error_dist_type,
                    q_hat_min=q_hat_min,
                    q_hat_max=q_hat_max,
                    q_hat_step=q_hat_step,
                )

            if save is not None:
                torch.save(output, f"{save}_output_{i}.pt")
                torch.save(labels, f"{save}_labels_{i}.pt")
                if calibration:
                    torch.save(q_hat, f"{save}_qhat_{i}.pt")
                    torch.save(probs_error_hat.mean(), f"{save}_probs_error_hat_mean_{i}.pt")
                if "min_proto_dist" in e_hat_type:
                    torch.save(min_proto_dist, f"{save}_min_proto_dist_raw_{i}.pt")

            pass

    accuracy = correct.item() / len(data_loader.dataset)

    return accuracy, execution_times, metrics_dict, (output_list, label_list), t_counter


def forward_pass(model: torch.nn.Module, data: tuple, device: torch.device = None):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model.to(device)

    all_outputs = []
    all_labels = []

    batch_size = 1000
    x_data, y_data = data

    with torch.no_grad():
        num_samples = len(y_data)

        for start in range(0, num_samples, batch_size):
            end = min(start + batch_size, num_samples)

            imgs = x_data[start:end]
            labels = y_data[start:end].squeeze().to(device)

            if isinstance(imgs, list):
                batch = [img.to(device) for img in imgs]
                outputs = model(batch)
            elif isinstance(imgs, tuple):
                outputs = model(imgs)
            else:
                outputs = model(imgs.to(device))

            all_outputs.append(outputs.cpu())
            all_labels.append(labels.cpu())

    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)

    return all_outputs, all_labels


def forward_pass_t3a_min_proto_dist(model: torch.nn.Module, data: tuple, device: torch.device = None):

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model.to(device)

    all_outputs = []
    all_labels = []
    all_min_proto_dist = []

    batch_size = 1000
    x_data, y_data = data

    with torch.no_grad():
        num_samples = len(y_data)

        for start in range(0, num_samples, batch_size):
            end = min(start + batch_size, num_samples)

            imgs = x_data[start:end]
            labels = y_data[start:end].squeeze().to(device)

            if isinstance(imgs, list):
                batch = [img.to(device) for img in imgs]
                outputs, min_proto_dist = model(batch, adapt=False, return_uncertainty=True, normalize_weights=False)
            elif isinstance(imgs, tuple):
                outputs, min_proto_dist = model(imgs, adapt=False, return_uncertainty=True, normalize_weights=False)
            else:
                outputs, min_proto_dist = model(
                    imgs.to(device), adapt=False, return_uncertainty=True, normalize_weights=False
                )

            all_min_proto_dist.append(min_proto_dist)
            all_outputs.append(outputs.cpu())
            all_labels.append(labels.cpu())

    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)
    all_min_proto_dist = torch.cat(all_min_proto_dist)
    return all_outputs, all_labels, all_min_proto_dist


def calibrate_model(
    model,
    data,
    device,
    q_value,
    q_hat_min=0.001,
    q_hat_max=0.99,
    q_hat_step=0.001,
    calibration_proc="jpmorgan",
    cutoff_fdp=0.2,
    cutoff_fdp_cont_calib_delta=0.0,
    calib_data_E_hat=None,
    calib_data_q_hat=None,
    loss_type=None,
    t=None,
    test_outputs=None,
    test_labels=None,
    e_hat_type=None,
    error_dist_type=None,
):

    model, adapt_method = deactivate_adaptation(model)
    batch_size = 1000
    x_data, y_data = data
    all_outputs = []
    all_labels = []
    all_min_proto_dist = []

    with torch.no_grad():
        num_samples = len(y_data)

        for start in range(0, num_samples, batch_size):
            end = min(start + batch_size, num_samples)

            imgs = x_data[start:end]
            labels = y_data[start:end].squeeze().to(device)

            # performs adaptation, but doesnt modify the internal state
            if adapt_method in ["lame"]:
                if isinstance(imgs, list):
                    batch = [img.to(device) for img in imgs]
                    outputs = model(batch)
                elif isinstance(imgs, tuple):
                    outputs = model(imgs)
                else:
                    outputs = model(imgs.to(device))

            elif adapt_method in ["source"]:
                if isinstance(imgs, list):
                    batch = [img.to(device) for img in imgs]
                    outputs = model(batch)
                elif isinstance(imgs, tuple):
                    outputs = model(imgs)
                else:
                    outputs = model(imgs.to(device))

            # performs adaptation, but modifies internal state if adapt=True (default)
            # TODO: add support for min_proto_dist
            elif adapt_method in ["t3a"]:
                if "min_proto_dist" in e_hat_type:
                    if isinstance(imgs, list):
                        batch = [img.to(device) for img in imgs]
                        outputs, min_proto_dist = model(batch, adapt=False, return_uncertainty=True)
                    elif isinstance(imgs, tuple):
                        outputs, min_proto_dist = model(imgs, adapt=False, return_uncertainty=True)
                    else:
                        outputs, min_proto_dist = model(imgs.to(device), adapt=False, return_uncertainty=True)

                    all_min_proto_dist.append(min_proto_dist)
                else:
                    if isinstance(imgs, list):
                        batch = [img.to(device) for img in imgs]
                        outputs = model(batch, adapt=False)
                    elif isinstance(imgs, tuple):
                        outputs = model(imgs, adapt=False)
                    else:
                        outputs = model(imgs.to(device), adapt=False)

            elif adapt_method == "vmfwe":
                if "min_proto_dist" in e_hat_type:
                    if isinstance(imgs, list):
                        batch = [img.to(device) for img in imgs]
                        outputs, min_proto_dist = model.forward_not_adapt(batch, return_uncertainty=True)
                    elif isinstance(imgs, tuple):
                        outputs, min_proto_dist = model.forward_not_adapt(imgs, return_uncertainty=True)
                    else:
                        outputs, min_proto_dist = model.forward_not_adapt(imgs.to(device), return_uncertainty=True)

                    all_min_proto_dist.append(min_proto_dist)

                else:
                    if isinstance(imgs, list):
                        batch = [img.to(device) for img in imgs]
                        outputs = model.forward_not_adapt(batch)
                    elif isinstance(imgs, tuple):
                        outputs = model.forward_not_adapt(imgs)
                    else:
                        outputs = model.forward_not_adapt(imgs.to(device))

            elif adapt_method == "cotta":
                if isinstance(imgs, list):
                    batch = [img.to(device) for img in imgs]
                    outputs = model.forward_not_adapt(batch)
                elif isinstance(imgs, tuple):
                    outputs = model.forward_not_adapt(imgs)
                else:
                    outputs = model.forward_not_adapt(imgs.to(device))

            # perform forward pass with adapted model state but no backprop
            elif adapt_method in ["shot", "sar", "tent"]:
                if isinstance(imgs, list):
                    batch = [img.to(device) for img in imgs]
                    outputs = model.model(batch)
                elif isinstance(imgs, tuple):
                    outputs = model.model(imgs)
                else:
                    outputs = model.model(imgs.to(device))

            all_outputs.append(outputs)
            all_labels.append(labels)

    all_outputs = torch.cat(all_outputs)
    all_labels = torch.cat(all_labels)
    if "min_proto_dist" in e_hat_type:
        all_min_proto_dist = torch.cat(all_min_proto_dist)

    q = torch.tensor([q_value], device=device)

    if e_hat_type != "max_class_prob_lame":  # check that outputs are not probabilities
        assert not (outputs > 0).all()
        # also check that rows do not sum to 1
        assert not (outputs.sum(axis=-1) == 1).all()

    # get E, E_hat
    if loss_type == "0_1_loss":
        E = compute_0_1_loss(outputs, labels)
    elif loss_type == "brier_score":
        E = compute_brier_score(outputs, labels)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    if error_dist_type == "expectation":
        E = E
    elif error_dist_type == "quantile":
        E = (E > q).float()
    else:
        raise ValueError(f"Unknown error distribution: {error_dist_type}")

    if e_hat_type == "max_class_prob":
        E_hat = compute_probs_error_max(outputs)
        q_hat = torch.arange(q_hat_min, q_hat_max, q_hat_step, device=device)
    elif e_hat_type == "max_class_prob_lame":
        E_hat = compute_probs_error_max_lame(outputs)
        q_hat = torch.arange(q_hat_min, q_hat_max, q_hat_step, device=device)
    elif e_hat_type == "energy":
        E_hat = compute_energy_score(outputs)
        q_hat = torch.arange(E_hat.min(), E_hat.max(), q_hat_step, device=device)
    elif "min_proto_dist" in e_hat_type:
        E_hat = all_min_proto_dist
        q_hat = torch.arange(E_hat.min(), E_hat.max(), q_hat_step, device=device)
    else:
        raise NotImplementedError(f"Unknown e_hat_type: {e_hat_type}")

    # calibration
    if calibration_proc == "jpmorgan":
        power = compute_power(E=E, E_hat=E_hat, q=q, q_hat=q_hat)
        fdp = compute_fdp(E=E, E_hat=E_hat, q=q, q_hat=q_hat)
        # with cutoff_fdp_cont_calib_delta, we use a more conservative calibration on \hat{q}_k
        if cutoff_fdp_cont_calib_delta is None:
            cutoff_fdp_cont_calib_delta = 0.0
        best_q, best_q_hat = calibrate(power, fdp, q, q_hat, cutoff=cutoff_fdp - cutoff_fdp_cont_calib_delta)
        E_hat_test = compute_probs_error_max(test_outputs)
        E_hat_ = torch.cat([E_hat, E_hat_test])
        q_hat_rank = torch.mean((calib_data_E_hat <= calib_data_q_hat.item()).float()).to(device)
        best_q_hat = torch.quantile(E_hat_, q_hat_rank)
        best_q = q

    elif calibration_proc == "max_f1":
        best_q_hat = calibrate_max_f1_cont(
            E=E,
            E_hat=E_hat,
            q_hat=q_hat,
            device=device,
        )
        best_q = q

    else:
        raise NotImplementedError()

    pfa = compute_pfa(E=E, E_hat=E_hat, q=best_q, q_hat=best_q_hat)

    pfn = compute_pfn(E=E, E_hat=E_hat, q=best_q, q_hat=best_q_hat)

    print(t)
    print("Calibration q_hat: ", best_q_hat, best_q)
    print("Calibration pfa: ", pfa)
    print("Calibration pfn: ", pfn)
    print("Calibration E_hat: ", E_hat.shape, E_hat.mean(), E_hat.std(), E_hat.min(), E_hat.max())

    return best_q_hat, pfa, pfn, E_hat


def compute_energy_score(logits, temperature=1.0):
    energy = -temperature * torch.logsumexp(logits / temperature, dim=-1)
    return energy


def deactivate_adaptation(model):
    # operates on a deepcopy of the model (except for lame and t3a, these two methods do not alternate the internal state of the model)

    if isinstance(model, tent.Tent):
        adapt_method = "tent"
        model = deepcopy(model)
        model.model.eval()
        model.eval()
        # Save model + optimizer + running stats
        model._saved_model_state = deepcopy(model.model.state_dict())
        model._saved_optimizer_state = deepcopy(model.optimizer.state_dict())

        # Disable grads
        for param in model.model.parameters():
            param.requires_grad = False

        # Freeze running stats in BN
        for m in model.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None

    elif isinstance(model, lame.LAME):
        adapt_method = "lame"

    elif isinstance(model, t3a.T3A):
        adapt_method = "t3a"

    elif isinstance(model, vMFWE):
        adapt_method = "vmfwe"

    elif isinstance(model, sar.SAR):
        adapt_method = "sar"
        model = deepcopy(model)
        model.model.eval()
        model.eval()
        # Save model + optimizer + running stats
        model._saved_model_state = deepcopy(model.model.state_dict())
        model._saved_optimizer_state = deepcopy(model.optimizer.state_dict())

        # Disable grads (layernorm/groupnorms)
        for param in model.model.parameters():
            param.requires_grad = False

        # Freeze running stats in BN
        for m in model.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None

    elif isinstance(model, shot.SHOT):
        adapt_method = "shot"
        model = deepcopy(model)
        model.model.eval()
        model.eval()
        # Save model + optimizer + running stats
        model._saved_model_state = deepcopy(model.model.state_dict())
        model._saved_optimizer_state = deepcopy(model.optimizer.state_dict())

        # Disable grads (layernorm/groupnorms)
        for param in model.model.parameters():
            param.requires_grad = False

        # Freeze running stats in BN
        for m in model.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None

    elif isinstance(model, cotta.CoTTA):
        adapt_method = "cotta"
        model = deepcopy(model)
        model.model.eval()
        model.eval()
        # Save model + optimizer + running stats
        model._saved_model_state = deepcopy(model.model.state_dict())
        model._saved_optimizer_state = deepcopy(model.optimizer.state_dict())

        # Disable grads (layernorm/groupnorms)
        for param in model.parameters():
            param.requires_grad = False

        # Freeze running stats in BN
        for m in model.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
    else:
        adapt_method = "source"
        print("SOURCE mode for deactivation")

    return model, adapt_method


def compare_model_buffers(model1, model2):
    buffers1 = dict(model1.named_buffers())
    buffers2 = dict(model2.named_buffers())
    diffs = []

    for name in buffers1:
        if name not in buffers2:
            print(f"Buffer only in model1: {name}")
            continue
        if not torch.allclose(buffers1[name], buffers2[name], atol=1e-6):
            diffs.append(name)

    for name in buffers2:
        if name not in buffers1:
            print(f"Buffer only in model2: {name}")

    print("Changed buffers:", diffs)
    return diffs


def activate_adaptation(model):
    if isinstance(model, tent.Tent) and hasattr(model, "_saved_model_state"):
        # Fully restore to pre-calibration state
        model.model.load_state_dict(model._saved_model_state)
        model.optimizer.load_state_dict(model._saved_optimizer_state)

        # Clean up
        del model._saved_model_state
        del model._saved_optimizer_state

        # Restore BN param grads etc.
        model = tent.configure_model(model)
        tent.check_model(model)

    if isinstance(model, lame.LAME):
        pass

    if isinstance(model, t3a.T3A):
        pass

    if isinstance(model, sar.SAR) and hasattr(model, "_saved_model_state"):
        # Fully restore to pre-calibration state
        model.model.load_state_dict(model._saved_model_state)
        model.optimizer.load_state_dict(model._saved_optimizer_state)

        # Clean up
        del model._saved_model_state
        del model._saved_optimizer_state

        # Restore BN param grads etc.
        model = sar.configure_model(model)
        sar.check_model(model)

    if isinstance(model, shot.SHOT) and hasattr(model, "_saved_model_state"):
        # Fully restore to pre-calibration state
        model.model.load_state_dict(model._saved_model_state)
        model.optimizer.load_state_dict(model._saved_optimizer_state)

        # Clean up
        del model._saved_model_state
        del model._saved_optimizer_state

        # Restore BN param grads etc.
        model = model.configure_model(model)

    return model


def compare_model_params(model1, model2):
    diffs = []
    for (name1, param1), (name2, param2) in zip(model1.named_parameters(), model2.named_parameters()):
        if not torch.allclose(param1, param2, atol=1e-6):
            diffs.append(name1)
    print("Changed parameters:", diffs)

    for name, buf1 in model1.named_buffers():
        buf2 = dict(model2.model.named_buffers())[name]
        if not torch.allclose(buf1, buf2, atol=1e-6):
            print(f"Changed buffer: {name}")

    return diffs


def print_bn_stats(model):
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            weight_mean = module.weight.data.mean().item()
            bias_mean = module.bias.data.mean().item()
            running_mean_mean = module.running_mean.mean().item() if module.running_mean is not None else None
            running_var_mean = module.running_var.mean().item() if module.running_var is not None else None

            print(f"{name}:")
            print(f"  weight mean       = {weight_mean:.6f}")
            print(f"  bias mean         = {bias_mean:.6f}")
            print(f"  running_mean mean = {running_mean_mean}")
            print(f"  running_var mean  = {running_var_mean}")


def compute_brier_score(
    logits: torch.Tensor, labels: torch.Tensor, mean_red: bool = False, c: int = 0.5
) -> torch.Tensor:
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
    brier_scores = c * ((probs - one_hot) ** 2).sum(dim=1)

    return brier_scores.mean().unsqueeze(0) if mean_red else brier_scores


def compute_false_negatives(E, E_hat, q, q_hat):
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

    S = (E_hat < q_hat).float()  # Shape (1, K, N)
    true_high_error = (E > q).float()  # Shape (M, 1, N) due to broadcasting

    numerator = torch.sum(S * true_high_error, dim=2)  # Sum over samples (N)
    denominator = len(E)
    false_negatives = numerator / (denominator + 0)

    return false_negatives  # .T.flip(dims=[0]) # Avoid division by zero, shape (M, K)


def compute_false_positives(E, E_hat, q, q_hat):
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
    denominator = len(E)

    false_positives = numerator / (denominator + 0)

    return false_positives  # .T.flip(dims=[0])  # Avoid division by zero, shape (M, K)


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

    return power  # .T.flip(dims=[0]) # Avoid division by zero, shape (M, K)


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

    return fdp  # .T.flip(dims=[0])  # Avoid division by zero, shape (M, K)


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


def calibrate_max_f1(E, E_hat, q_hat):
    f1_scores = [f1_score(E, E_hat > _q_hat) for _q_hat in q_hat]
    best_q_hat = q_hat[np.argmax(f1_scores)]
    return best_q_hat


def calibrate_max_f1_torch(E, q, E_hat, q_hat):
    """
    Vectorized F1 score calibration over multiple q_hat thresholds.

    Args:
        E (torch.Tensor): Ground truth binary labels (0 or 1), shape (N,)
        E_hat (torch.Tensor): Predicted continuous scores, shape (N,)
        q_hat (torch.Tensor): Thresholds to evaluate, shape (M,)

    Returns:
        best_q_hat (torch.Tensor): Single best threshold, shape (1,)
    """
    E = E.int()
    E_hat = E_hat.unsqueeze(0)  # shape (1, N)
    E = E.unsqueeze(0)  # shape (1, N)
    q_hat = q_hat.unsqueeze(1)  # shape (M, 1)
    q = q.unsqueeze(1)  # shape (M, 1)

    # Compute predicted labels for each q_hat threshold (M, N)
    preds = (E_hat > q_hat).int()

    # Expand true labels (1, N)
    gt = (E > q).int()

    # Calculate TP, FP, FN per threshold
    tp = (preds * gt).sum(dim=1).float()
    fp = ((1 - gt) * preds).sum(dim=1).float()
    fn = (gt * (1 - preds)).sum(dim=1).float()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    # Find best threshold
    best_idx = torch.argmax(f1)
    best_q_hat = q_hat[best_idx]

    return best_q_hat.squeeze()  # return scalar tensor


def calibrate_max_f1_q(
    E,
    q,
    E_hat,
    q_hat,
):
    """
    Find the optimal threshold pair (q, q_hat) that maximizes the F1 score.

    Parameters:
    E: Array of continuous error values between 0 and 1
    E_hat: Array of predicted error values
    q: Array of thresholds for E
    q_hat: Array of thresholds for E_hat

    Returns:
    best_q: Optimal threshold for E
    best_q_hat: Optimal threshold for E_hat
    max_f1: Maximum F1 score achieved
    """
    max_f1 = -1
    best_q = None
    best_q_hat = None

    # Iterate over all possible pairs of thresholds
    for q_i in q:
        E_binary = E > q_i  # Convert continuous E to binary using threshold q_i

        for q_hat_i in q_hat:
            E_hat_binary = E_hat > q_hat_i  # Apply threshold to E_hat

            # Calculate F1 score for this pair of thresholds
            current_f1 = f1_score(E_binary, E_hat_binary)

            # Update if we found a better F1 score
            if current_f1 > max_f1:
                max_f1 = current_f1
                best_q = q_i
                best_q_hat = q_hat_i

    return best_q, best_q_hat, max_f1


def calibrate_max_f1_cont(E, E_hat, q_hat, device):
    _E = E.cpu().numpy()
    _E_hat = E_hat.cpu().numpy()
    _q_hat = q_hat.cpu().numpy()
    f1_scores = [f1_score(_E, _E_hat > q_hat_i) for q_hat_i in _q_hat]
    best_q_hat = _q_hat[np.argmax(f1_scores)]
    return torch.tensor([best_q_hat], device=device)


def compute_0_1_loss(logits, labels):
    preds = torch.argmax(logits, dim=-1)
    errors = (preds != labels).float()
    return errors


def compute_probs_error_max(logits):

    # Convert logits to probabilities using softmax
    probs = F.softmax(logits, dim=-1)

    # Get the true class probabilities
    probs_error = 1 - torch.max(probs, dim=-1).values

    # Compute 1 - p(y)
    return probs_error


def compute_probs_error_max_lame(probs):

    # Get the true class probabilities
    probs_error = 1 - torch.max(probs, dim=-1).values

    # Compute 1 - p(y)
    return probs_error


def compute_positive_rate(E, q, mean_red=False):
    # Create mask for conditions
    mask = E > q

    # Compute share of valid samples
    if mean_red:
        return mask  # .float().mean().unsqueeze(-1)
    return mask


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

    # Get the true class probabilities
    true_class_probs = probs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    # Compute 1 - p(y)
    return 1 - true_class_probs


def compute_pfa(E, E_hat, q, q_hat):
    """
    Computes the share of samples where r_hat > q_hat and E < q.

    Parameters:
        q (float): Threshold for true errors.
        q_hat (float): Threshold for estimated errors.
        r_hat (torch.Tensor): Estimated errors, shape (N,).
        E (torch.Tensor): True errors, shape (N,).

    Returns:
        float: Share of samples satisfying the condition.
    """
    # Create mask for conditions
    mask = (E_hat > q_hat) & (E <= q)

    # Compute share of valid samples
    return mask.float().mean()  # Convert to scalar


def compute_pfn(E, E_hat, q, q_hat):
    """
    Computes the share of samples where E_hat <= q_hat and E > q.

    Parameters:
        q (float): Threshold for true errors.
        q_hat (float): Threshold for estimated errors.
        E_hat (torch.Tensor): Estimated errors, shape (N,).
        E (torch.Tensor): True errors, shape (N,).

    Returns:
        float: Share of samples satisfying the condition.
    """
    # Create mask for conditions
    mask = (E_hat <= q_hat) & (E > q)

    # Compute share of valid samples
    return mask.float().mean().unsqueeze(-1)


def compute_wn(n_calib, alpha_calib):
    return (np.log(2) - np.log(alpha_calib)) / (2 * n_calib)


def compute_false_alarm(E, E_hat, q, q_hat):
    """
    Computes the share of samples where r_hat > q_hat and E < q.

    Parameters:
        q (float): Threshold for true errors.
        q_hat (float): Threshold for estimated errors.
        r_hat (torch.Tensor): Estimated errors, shape (N,).
        E (torch.Tensor): True errors, shape (N,).

    Returns:
        float: Share of samples satisfying the condition.
    """
    # Create mask for conditions
    mask = (E_hat > q_hat) & (E <= q)

    return mask.float()


def compute_high_error(E, q):
    """
    Computes the share of samples where r_hat > q_hat and E < q.

    Parameters:
        q (float): Threshold for true errors.
        E (torch.Tensor): True errors, shape (N,).

    Returns:
        float: Share of samples satisfying the condition.
    """
    mask = E > q

    return mask.float()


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
