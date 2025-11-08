import logging
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_curve, auc
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from hydra.utils import to_absolute_path
from dcids.utils import get_device
from dcids.models import DCIDSModelFactory
from dcids.evt import load_evt_collection

logger = logging.getLogger(__name__)
UNKNOWN_LABEL_ID = -1
OPEN_SET_LABEL_ID = 99

def run_evaluate(cfg):
    device = get_device()
    logger.info("--- Starting DC-IDS Evaluation ---")
    test_data_path = to_absolute_path(cfg.paths.test_data)
    class_names_path = to_absolute_path(cfg.paths.class_names)
    figure_dir = to_absolute_path(cfg.paths.figures_dir)
    os.makedirs(figure_dir, exist_ok=True)

    model_factory = DCIDSModelFactory(cfg.model)
    loss_fn_recon = nn.MSELoss(reduction='none')

    value_stack = model_factory.create_value_network().to(device)
    encoder = value_stack.encoder
    decoder = value_stack.decoder

    prior_net = encoder.prior
    recognition_net = encoder.recognition
    value_net_main = decoder.main_q

    prior_net.load_state_dict(torch.load(to_absolute_path(cfg.paths.prior_network), map_location=device))
    recognition_net.load_state_dict(torch.load(to_absolute_path(cfg.paths.recognition_network), map_location=device))
    value_net_main.load_state_dict(torch.load(to_absolute_path(cfg.paths.value_network_main), map_location=device))
    decoder.target_q.load_state_dict(value_net_main.state_dict())

    prior_net.eval()
    recognition_net.eval()
    value_net_main.eval()

    generation_net = model_factory.create_generation_network().to(device)
    generation_net.load_state_dict(torch.load(to_absolute_path(cfg.paths.generation_network), map_location=device))
    generation_net.eval()

    evt_models = load_evt_collection(to_absolute_path(cfg.paths.evt_model))
    # Load EVT meta (thresholds), fallback to config if absent
    evt_meta_path = to_absolute_path(cfg.paths.evt_meta)
    delta_global = float(cfg.training.evt_decision_threshold)
    try:
        if os.path.exists(evt_meta_path):
            with open(evt_meta_path, 'r') as f:
                meta = json.load(f)
                delta_global = float(meta.get('global_delta', delta_global))
                logger.info(f"Loaded EVT global δ={delta_global:.6g} from meta file")
    except Exception:
        logger.warning("Failed to load EVT meta; using config threshold.", exc_info=True)
    data = torch.load(test_data_path)
    loader = DataLoader(TensorDataset(data['features'], data['labels']), batch_size=cfg.training.batch_size, shuffle=False)

    with open(class_names_path, 'r') as f:
        int_to_class = {int(k): v for k, v in json.load(f).items()}
    known_class_names = list(int_to_class.values())
    all_class_names = known_class_names + ['Unknown']

    all_recon_probs = []
    all_results_data = []
    all_final_preds = []
    all_true_labels = []
    pre_evt_preds = []
    evt_threshold = max(0.0, min(1.0, float(delta_global)))

    with torch.no_grad():
        for states_s, true_labels in loader:
            states_s = states_s.to(device)
            mu_p, _ = prior_net(states_s)
            q_values = value_net_main(mu_p, states_s)
            pred_known = q_values.argmax(dim=1)
            a1_pred = F.one_hot(pred_known, num_classes=cfg.model.num_actions).float()
            mu_q, _ = recognition_net(states_s, a1_pred)
            s_recon = generation_net(mu_q, a1_pred)
            recon_errors_mean = loss_fn_recon(s_recon, states_s).mean(dim=1)
            recon_errors_sum = ((s_recon - states_s) ** 2).sum(dim=1)
            

            final_preds_batch = pred_known.clone()
            for i in range(recon_errors_mean.shape[0]):
                r = float(recon_errors_mean[i].item())
                true_label = true_labels[i].item()
                pred_label = pred_known[i].item()
                evt_model = evt_models.get(pred_label)
                p_unknown = evt_model.predict_probability_unknown(r) if evt_model else 0.0
                all_recon_probs.append((p_unknown, true_label == UNKNOWN_LABEL_ID))
                all_results_data.append((true_label, pred_label, recon_errors_mean[i].item(), recon_errors_sum[i].item()))
                if p_unknown >= evt_threshold:
                    final_preds_batch[i] = OPEN_SET_LABEL_ID
            pre_evt_preds.extend(pred_known.cpu().numpy())
            all_true_labels.extend(true_labels.cpu().numpy())
            all_final_preds.extend(final_preds_batch.cpu().numpy())

    y_true = np.array(all_true_labels)
    y_pred = np.array(all_final_preds)
    y_true[y_true == UNKNOWN_LABEL_ID] = OPEN_SET_LABEL_ID

    f1_micro = f1_score(y_true, y_pred, average='micro')
    f1_macro = f1_score(y_true, y_pred, average='macro')
    logger.info(f"F1 Micro: {f1_micro:.4f} | F1 Macro: {f1_macro:.4f}")

    report = classification_report(y_true, y_pred, target_names=all_class_names, digits=4, zero_division=0)
    print("\nClassification Report (All Classes):\n")
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=all_class_names, columns=all_class_names)
    print("\nConfusion Matrix (All Classes):\n")
    print(cm_df)

    # Normalized open-set confusion matrix (Fig. 10 style)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(cm_norm, cmap=plt.get_cmap('Blues'), vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(all_class_names)))
    ax.set_yticks(np.arange(len(all_class_names)))
    ax.set_xticklabels(all_class_names, rotation=45, ha='right')
    ax.set_yticklabels(all_class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_norm[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha='center',
                va='center',
                color='white' if val > 0.5 else 'black',
                fontsize=9,
            )
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_title('Confusion matrix of the unknown attack recognition module')
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.1f'))
    fig.tight_layout()
    fig10_path = os.path.join(figure_dir, 'fig10_cm_open_set.png')
    fig.savefig(fig10_path, dpi=300)
    plt.close(fig)
    # Also save legacy name
    # plt.savefig(os.path.join(figure_dir, 'confusion_matrix.png'))

    if all_recon_probs:
        y_true_binary = np.array([int(is_unknown) for _, is_unknown in all_recon_probs])
        y_score_binary = np.array([prob for prob, _ in all_recon_probs])
        if y_true_binary.max() == y_true_binary.min():
            logger.warning("Skipping ROC plot because only one class is present in the ground truth.")
        else:
            fpr, tpr, _ = roc_curve(y_true_binary, y_score_binary)
            roc_auc = auc(fpr, tpr)

            fig, ax = plt.subplots(figsize=(6, 4.8))
            ax.plot(
                fpr,
                tpr,
                color='#d62728',
                linewidth=2.5,
                label=f'DC-IDS (AUC = {roc_auc:.4f})',
            )
            ax.plot(
                [0, 1],
                [0, 1],
                color='#4d4d4d',
                linestyle='--',
                linewidth=1.2,
                label='Random guess',
            )
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.05)
            ax.set_xlabel('FPR of known traffic')
            ax.set_ylabel('TPR of unknown attacks')
            ax.set_title('Tradeoff between the TPR of unknown attacks and the FPR of known traffic')
            ax.legend(loc="lower right", frameon=False)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            fig.tight_layout()
            roc_path = os.path.join(figure_dir, 'roc_curve.png')
            fig.savefig(roc_path, dpi=300)
            plt.close(fig)
    else:
        logger.warning("No ROC data collected; skipping ROC plot.")

    # Histograms
    df_results = pd.DataFrame(all_results_data, columns=['y_true','y_pred_known','recon_error_mean','recon_error_sum'])
    df_results['y_true'] = df_results['y_true'].replace(UNKNOWN_LABEL_ID, OPEN_SET_LABEL_ID)

    def plot_hist(class_name, fname):
        id_map = {v:k for k,v in int_to_class.items()}
        cid = id_map.get(class_name, None)
        if cid is None:
            logger.warning(f"Class {class_name} not found for histogram.")
            return
        known_err = df_results[df_results['y_true'] == cid]['recon_error_sum'].to_numpy()
        unk_as_known_err = df_results[
            (df_results['y_true'] == OPEN_SET_LABEL_ID) & (df_results['y_pred_known'] == cid)
        ]['recon_error_sum'].to_numpy()
        pretty_labels = {'ddos': 'DDoS', 'xss': 'XSS', 'password': 'Password'}
        pretty_name = pretty_labels.get(class_name.lower(), class_name.title())
        if len(known_err) == 0 and len(unk_as_known_err) == 0:
            logger.warning("No histogram data for class %s", pretty_name)
            return
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        bins = 40
        all_err = np.concatenate([known_err, unk_as_known_err]) if (len(known_err) + len(unk_as_known_err)) > 0 else np.array([0.0])
        hi_clip = np.percentile(all_err, 99.5)
        if len(known_err) > 0:
            ax.hist(
                known_err[known_err <= hi_clip],
                bins=bins,
                color='#4c78a8',
                alpha=0.85,
                edgecolor='white',
                density=True,
                label=f'reconstruction error of {pretty_name}',
            )
        if len(unk_as_known_err) > 0:
            ax.hist(
                unk_as_known_err[unk_as_known_err <= hi_clip],
                bins=bins,
                color='#f5a623',
                alpha=0.65,
                edgecolor='white',
                density=True,
                label='reconstruction error of unknown attacks',
            )
        ax.set_title(f'Reconstruction error of {pretty_name} and unknown malicious attacks')
        ax.set_xlabel('Reconstruction Error')
        ax.set_ylabel('Relative Quantity')
        ax.set_xlim(0, max(np.percentile(all_err, 99.0), 0.5))
        ax.legend(loc='upper right', frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(figure_dir, fname), dpi=300)
        plt.close(fig)

    plot_hist('ddos', 'fig8_hist_ddos_vs_unknown.png')
    plot_hist('password', 'fig9_hist_password_vs_unknown.png')

    # Confusion matrix before EVT (known traffic module only)
    pre_evt_preds_arr = np.array(pre_evt_preds)
    y_true_known_module = y_true.copy()
    cm_known = confusion_matrix(
        y_true_known_module,
        pre_evt_preds_arr,
        labels=list(range(cfg.model.num_actions)) + [OPEN_SET_LABEL_ID],
    )
    cm_known_df = pd.DataFrame(
        cm_known,
        index=all_class_names,
        columns=known_class_names + ['Unknown (treated as known)'],
    )
    # Normalized known-module CM (Fig. 7 style)
    cm_known_norm = cm_known.astype(float) / cm_known.sum(axis=1, keepdims=True)
    fig2, ax2 = plt.subplots(figsize=(6, 5.5))
    im2 = ax2.imshow(cm_known_norm, cmap=plt.get_cmap('Blues'), vmin=0, vmax=1)
    ax2.set_xticks(np.arange(len(known_class_names)))
    ax2.set_yticks(np.arange(len(known_class_names)))
    ax2.set_xticklabels(known_class_names, rotation=45, ha='right')
    ax2.set_yticklabels(known_class_names)
    for i in range(cm_known.shape[0]):
        for j in range(cm_known.shape[1]):
            val = cm_known_norm[i, j]
            ax2.text(
                j,
                i,
                f"{val:.2f}",
                ha='center',
                va='center',
                color='white' if val > 0.5 else 'black',
                fontsize=9,
            )
    ax2.set_xlabel('Predicted label')
    ax2.set_ylabel('True label')
    ax2.set_title('Confusion matrix of the known traffic classification module')
    cbar2 = fig2.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.1f'))
    fig2.tight_layout()
    fig2.savefig(os.path.join(figure_dir, 'fig7_cm_known.png'), dpi=300)
    plt.close(fig2)
    # Also save legacy name
    # plt.savefig(os.path.join(figure_dir, 'confusion_matrix_known_module.png'))

    # Summary metrics
    known_mask = (y_true != OPEN_SET_LABEL_ID)
    unk_mask = ~known_mask
    known_acc = np.mean(y_pred[known_mask] == y_true[known_mask]) if known_mask.any() else 1.0
    unk_rec = np.mean(y_pred[unk_mask] == OPEN_SET_LABEL_ID) if unk_mask.any() else 1.0
    overall = np.mean(y_pred == y_true)
    logger.info("Summary: Known acc=%.4f | Unknown recall=%.4f | Overall=%.4f", known_acc, unk_rec, overall)
