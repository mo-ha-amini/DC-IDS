import logging
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from hydra.utils import to_absolute_path
from tqdm import tqdm
from scipy.stats import genpareto

from dcids.utils import get_device
from dcids.models import DCIDSModelFactory
from dcids.evt import EVTModel, save_evt_collection

logger = logging.getLogger(__name__)


def run_fit_evt(cfg):
    device = get_device()
    logger.info("--- Starting EVT Model Fitting ---")

    val_data_path = to_absolute_path(cfg.paths.val_data)
    recognition_net_path = to_absolute_path(cfg.paths.recognition_network)
    generation_net_path = to_absolute_path(cfg.paths.generation_network)
    evt_model_path = to_absolute_path(cfg.paths.evt_model)
    evt_meta_path = to_absolute_path(cfg.paths.evt_meta)

    model_factory = DCIDSModelFactory(cfg.model)
    loss_fn = nn.MSELoss(reduction='none')

    value_stack = model_factory.create_value_network().to(device)
    encoder = value_stack.encoder
    decoder = value_stack.decoder

    recognition_net = encoder.recognition
    prior_net = encoder.prior
    value_net = decoder.main_q

    recognition_net.load_state_dict(torch.load(recognition_net_path, map_location=device))
    prior_net.load_state_dict(torch.load(to_absolute_path(cfg.paths.prior_network), map_location=device))
    value_net.load_state_dict(torch.load(to_absolute_path(cfg.paths.value_network_main), map_location=device))
    decoder.target_q.load_state_dict(value_net.state_dict())

    recognition_net.eval()
    prior_net.eval()
    value_net.eval()

    generation_net = model_factory.create_generation_network().to(device)
    generation_net.load_state_dict(torch.load(generation_net_path, map_location=device))
    generation_net.eval()

    # Load KNOWN validation split for EVT fitting and threshold calibration
    val = torch.load(val_data_path)
    X_val = val['features']
    y_val = val['labels']
    loader_val = DataLoader(TensorDataset(X_val, y_val), batch_size=cfg.training.batch_size, shuffle=False)

    # Per-class errors computed on correctly classified validation samples
    per_class_errs = {cls_id: [] for cls_id in range(cfg.model.num_actions)}
    with torch.no_grad():
        for states_s, true_actions in tqdm(loader_val, desc="Calculating Validation Errors"):
            states_s = states_s.to(device)
            true_actions = true_actions.to(device)
            mu_p, _ = prior_net(states_s)
            preds = value_net(mu_p, states_s).argmax(dim=1)

            a1 = F.one_hot(preds, num_classes=cfg.model.num_actions).float()
            mu_q, _ = recognition_net(states_s, a1)
            s_recon = generation_net(mu_q, a1)
            errs = loss_fn(s_recon, states_s).mean(dim=1)

            for cls_id in torch.unique(true_actions).tolist():
                mask = (true_actions == cls_id) & (preds == cls_id)
                if mask.any():
                    per_class_errs[int(cls_id)].append(errs[mask].cpu().numpy())

    # Fit per-class EVT with threshold u at q-quantile of error
    evt_models = {}
    q = float(getattr(cfg.training, 'evt_q', 0.95))
    for cls_id, chunks in per_class_errs.items():
        errs = np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)
        if len(errs) < 5:
            logger.warning("Insufficient validation errors for class %d; skipping EVT.", cls_id)
            continue
        u = float(np.quantile(errs, q))
        tail = errs[errs > u] - u
        if len(tail) < 5:
            logger.warning("Insufficient tail for class %d; adjusting percentile.", cls_id)
            u = float(np.quantile(errs, min(0.99, q)))
            tail = errs[errs > u] - u
        shape, loc, scale = genpareto.fit(tail, floc=0)
        evt = EVTModel(tail_size_percent=getattr(cfg.training, 'evt_tail_size', 0.1))
        evt.threshold_u = u
        evt.gpd_params = (float(shape), float(loc), float(scale))
        evt_models[cls_id] = evt
        logger.info("Fitted EVT for class %d with %d validation samples (u=%.6f).", cls_id, len(errs), u)

    if not evt_models:
        raise RuntimeError("Failed to fit any EVT models on validation. Check model predictions and data.")

    save_evt_collection(evt_models, evt_model_path)

    # Calibrate global δ by achieving target known-FPR on validation (quantile preferred)
    target_fpr = float(getattr(cfg.training, 'evt_target_known_fpr', 0.01))
    delta_grid = getattr(cfg.training, 'evt_delta_grid', [1e-6, 0.99, 200])
    lo, hi, npoints = float(delta_grid[0]), float(delta_grid[1]), int(delta_grid[2])

    # Compute p-values for validation known
    pvals_all = []
    y_true_all = []
    preds_all = []
    with torch.no_grad():
        for states_s, labels in DataLoader(TensorDataset(X_val, y_val), batch_size=cfg.training.batch_size, shuffle=False):
            states_s = states_s.to(device)
            labels = labels.to(device)
            mu_p, _ = prior_net(states_s)
            preds = value_net(mu_p, states_s).argmax(dim=1)
            a1 = F.one_hot(preds, num_classes=cfg.model.num_actions).float()
            mu_r, _ = recognition_net(states_s, a1)
            s_recon = generation_net(mu_r, a1)
            errs = loss_fn(s_recon, states_s).mean(dim=1)
            for i in range(len(states_s)):
                k = int(preds[i].item())
                e = float(errs[i].item())
                model = evt_models.get(k)
                p_unknown = model.predict_probability_unknown(e) if model is not None else 0.0
                pvals_all.append(p_unknown)
                y_true_all.append(int(labels[i].item()))
                preds_all.append(k)

    pvals_all = np.array(pvals_all)
    y_true_all = np.array(y_true_all)
    preds_all = np.array(preds_all)
    correct_mask = (y_true_all == preds_all)

    # Quantile calibration
    p_corr = pvals_all[correct_mask]
    if p_corr.size >= 10:
        qf = 1.0 - target_fpr
        qf = min(max(qf, 0.0), 1.0)
        delta_global = float(np.quantile(p_corr, qf))
        logger.info("Calibrated global δ=%.6g by quantile for known-FPR≈%.3f on validation.", delta_global, target_fpr)
    else:
        # Fallback grid (conservative)
        grid = np.logspace(np.log10(lo), np.log10(hi), num=npoints)
        fprs = []
        for d in grid:
            rej = (pvals_all >= d) & correct_mask
            fprs.append(rej.mean())
        ok = [d for d, fpr in zip(grid, fprs) if fpr <= target_fpr]
        delta_global = float(ok[-1] if ok else grid[-1])
        logger.info("Calibrated global δ=%.6g by grid for known-FPR≤%.3f on validation.", delta_global, target_fpr)

    # Save meta with calibrated thresholds
    meta = {
        'per_class': bool(getattr(cfg.training, 'evt_per_class', False)),
        'global_delta': delta_global,
        'delta_per_class': {},
    }
    try:
        with open(evt_meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        logger.info("Saved EVT meta (thresholds) to %s", evt_meta_path)
    except Exception:
        logger.warning("Failed to save EVT meta thresholds.", exc_info=True)
