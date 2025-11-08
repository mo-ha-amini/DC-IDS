import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import trange  # kept if needed elsewhere; not used in current loop
from hydra.utils import to_absolute_path
from dcids.utils import get_device, reparameterization_trick
from dcids.models import DCIDSModelFactory

logger = logging.getLogger(__name__)

def run_train_generator(cfg):
    device = get_device()
    logger.info("--- Starting Generator Training ---")
    train_data_path = to_absolute_path(cfg.paths.train_data)
    recognition_net_path = to_absolute_path(cfg.paths.recognition_network)
    generation_net_path = to_absolute_path(cfg.paths.generation_network)

    model_factory = DCIDSModelFactory(cfg.model)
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
    generation_net.train()

    data = torch.load(train_data_path)
    features_all = data['features']
    labels_all = data['labels']
    full_loader = DataLoader(TensorDataset(features_all, labels_all), batch_size=cfg.training.batch_size, shuffle=False)

    correct_mask_parts = []
    with torch.no_grad():
        for states_s, true_actions_a_t in full_loader:
            states_s = states_s.to(device)
            true_actions_a_t = true_actions_a_t.to(device)
            mu_p, _ = prior_net(states_s)
            q_values = value_net(mu_p, states_s)
            preds = q_values.argmax(dim=1)
            correct_mask_parts.append((preds == true_actions_a_t).cpu())
    correct_mask = torch.cat(correct_mask_parts, dim=0)

    if correct_mask.sum().item() == 0:
        raise RuntimeError("No correctly classified samples found; cannot train generation network per paper requirements.")

    features_filtered = features_all[correct_mask]
    labels_filtered = labels_all[correct_mask]
    logger.info(
        "Using %d/%d (%.2f%%) correctly classified samples to train the generation network.",
        features_filtered.shape[0],
        features_all.shape[0],
        100.0 * features_filtered.shape[0] / max(1, features_all.shape[0]),
    )

    train_dataset = TensorDataset(features_filtered, labels_filtered)
    train_loader = DataLoader(train_dataset, batch_size=cfg.training.batch_size, shuffle=True)

    optimizer = optim.Adam(generation_net.parameters(), lr=cfg.training.lr_generator)
    loss_fn = nn.MSELoss()

    # Train for the configured number of epochs (paper: optimize decoder with MSE)
    for epoch in range(cfg.training.generator_epochs):
        total_loss = 0.0
        for states_s, true_actions_a_t in train_loader:
            states_s = states_s.to(device)
            true_actions_a_t = true_actions_a_t.to(device)
            with torch.no_grad():
                mu_q, log_var_q = recognition_net(states_s, true_actions_a_t)
                latent_z = reparameterization_trick(mu_q, log_var_q)
            s_recon = generation_net(latent_z, true_actions_a_t)
            loss = loss_fn(s_recon, states_s)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            logger.info(
                f"Epoch {epoch+1:02d} | Avg Recon MSE: {total_loss/max(1, len(train_loader)):.6f}"
            )
    torch.save(generation_net.state_dict(), generation_net_path)
    logger.info(f"Generation network saved to {generation_net_path}")
