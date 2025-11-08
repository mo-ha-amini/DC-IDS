import os
import logging
import torch
from tqdm.auto import trange
from hydra.utils import to_absolute_path
from dcids.utils import get_device, soft_update_target_network
from dcids.models import DCIDSModelFactory
from dcids.environment import IIoTIntrusionEnv
from dcids.replay_buffer import ExperienceReplayBuffer
from dcids.agent import DCIDSAgent
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def run_train_agent(cfg):
    device = get_device()
    logger.info("--- Starting DC-IDS Agent Training ---")
    train_data_path = to_absolute_path(cfg.paths.train_data)
    model_dir = to_absolute_path(cfg.paths.model_dir)
    figure_dir = to_absolute_path(cfg.paths.figures_dir)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(figure_dir, exist_ok=True)

    env = IIoTIntrusionEnv(
        processed_data_path=train_data_path,
        steps_per_episode=cfg.training.steps_per_episode,
    )
    model_factory = DCIDSModelFactory(cfg.model)
    if (
        cfg.model.state_dim != env.feature_dim
        or cfg.model.num_actions != env.num_actions_nt
    ):
        logger.error(
            "Config/Env mismatch. Run preprocess and update conf/model/dcids.yaml."
        )
        raise ValueError("Config/Environment dimension mismatch")

    buffer = ExperienceReplayBuffer(cfg.training.replay_buffer_size)
    agent = DCIDSAgent(model_factory, cfg.training, device)

    from dcids.policy import EpsilonScheduler, EpsilonGreedyPolicy

    policy = EpsilonGreedyPolicy(
        agent.prior_net, agent.value_net_main, cfg.model.num_actions, device
    )
    epsilon_scheduler = EpsilonScheduler(cfg.training)

    total_steps = 0
    episode_rewards = []
    for k in range(cfg.training.episodes):
        state_s, info = env.reset()
        episode_reward = 0
        episode_correct = 0
        steps_taken = 0
        for t in range(cfg.training.steps_per_episode):
            # Select action with epsilon-greedy
            epsilon = epsilon_scheduler.get_epsilon()
            action_a_t = policy.select_action(state_s, epsilon)
            next_state_s, reward_r, terminated, truncated, info = env.step(action_a_t)
            true_action_a_t = info.get("true_label")
            done = float(terminated or truncated)
            buffer.push(
                state_s, action_a_t, reward_r, next_state_s, done, true_action_a_t
            )
            state_s = next_state_s
            total_steps += 1
            episode_reward += reward_r
            episode_correct += int(reward_r > 0)
            steps_taken += 1
            if len(buffer) > cfg.training.min_buffer_size:
                batch = buffer.sample(cfg.training.batch_size, device)
                td_loss, kl_loss, avg_q = agent.train_step(batch)
                if total_steps % cfg.training.target_update_freq == 0:
                    soft_update_target_network(
                        agent.value_net_main, agent.value_net_target, cfg.training.tau
                    )
            if terminated:
                break
        epsilon_scheduler.step()
        episode_rewards.append(episode_reward)
        if (k + 1) % 10 == 0 or k == 0:
            if len(buffer) > cfg.training.min_buffer_size:
                acc = episode_correct / max(1, steps_taken)
                logger.info(
                    f"[Episode {k+1:04d}] Reward: {episode_reward:5.0f} "
                    f"| Acc: {acc:.3f} | Eps: {epsilon:.4f} "
                    f"| TD: {td_loss:.5f} | KL: {kl_loss:.5f} | AvgQ: {avg_q:.3f}"
                )
            else:
                logger.info(
                    f"[Episode {k+1:04d}] Filling buffer... ({len(buffer)}/{cfg.training.min_buffer_size})"
                )
    logger.info("Training complete. Saving models...")
    torch.save(agent.prior_net.state_dict(), to_absolute_path(cfg.paths.prior_network))
    torch.save(
        agent.recognition_net.state_dict(),
        to_absolute_path(cfg.paths.recognition_network),
    )
    torch.save(
        agent.value_net_main.state_dict(),
        to_absolute_path(cfg.paths.value_network_main),
    )
    logger.info(f"RL agent models saved to {model_dir}")

    # Plot DQN episode rewards (paper Fig. 6 analogue)
    try:
        if not episode_rewards:
            logger.warning("No episode rewards recorded; skipping reward plot.")
        else:
            fig, ax = plt.subplots(figsize=(6.2, 4.5))
            episodes = list(range(1, len(episode_rewards) + 1))
            ax.plot(episodes, episode_rewards, color="#1f77b4", linewidth=1.6)
            ax.set_xlabel("episode")
            ax.set_ylabel("reward")
            ax.set_title("DQN episode reward of the DC-IDS model")
            ax.set_xlim(0, len(episode_rewards) + 1)
            y_min = min(min(episode_rewards), -60)
            y_max = max(max(episode_rewards), 100)
            ax.set_ylim(y_min - 5, y_max + 5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            fig.tight_layout()
            out_path2 = os.path.join(figure_dir, "fig6_reward_curve.png")
            fig.savefig(out_path2, dpi=300)
            plt.close(fig)
            logger.info(f"Saved episode reward plot to {out_path2}")
    except Exception:
        logger.warning("Failed to plot episode rewards", exc_info=True)
