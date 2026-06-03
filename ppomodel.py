import torch
import numpy as np
import torch.nn as nn
from pong_training import PongGame
import random
from tensordict.nn import TensorDictModule
from torchrl.collectors import Collector
from torch import multiprocessing
from collections import defaultdict
import matplotlib.pyplot as plt
from tensordict.nn.distributions import NormalParamExtractor
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import TransformedEnv, StepCounter
from torchrl.modules import ProbabilisticActor, TanhNormal
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from tqdm import tqdm
from torchrl.envs import EnvBase
from torchrl.data.tensor_specs import Bounded, Unbounded, Composite
from tensordict import TensorDict

is_fork = multiprocessing.get_start_method() == "fork"
device = (
    torch.device(0)
    if torch.cuda.is_available() and not is_fork
    else torch.device("cpu")
)


HEIGHT = 600
lr = 1e-4
max_grad_norm = 1.0
frames_per_batch = 1000
total_frames = 500_000
sub_batch_size = 64
num_epochs = 4
clip_epsilon = 0.15
gamma = 0.99
lmbda = 0.95
entropy_eps = 2e-3
corriculum = False
SEEDS = [0, 1, 2]


stage_ref = [3]


class PongEnv(EnvBase):
    def __init__(self, device="cpu"):
        super().__init__(device=device)
        self.game = PongGame()
        self.observation_spec = Composite(
            observation=Bounded(low=-1., high=1., shape=(6,), dtype=torch.float32, device=device)
        )
        self.action_spec = Bounded(low=0., high=1., shape=(1,), dtype=torch.float32, device=device)
        self.reward_spec = Unbounded(shape=(1,), dtype=torch.float32, device=device)

    def _reset(self, tensordict=None):
        obs = self.game.reset(stage=stage_ref[0])
        return TensorDict({"observation": torch.tensor(obs, device=self.device)}, batch_size=[])

    def _step(self, tensordict):
        action = tensordict["action"].item() * HEIGHT
        obs, reward, done = self.game.step(action)
        return TensorDict({
            "observation": torch.tensor(obs, device=self.device),
            "reward":      torch.tensor([reward], device=self.device),
            "done":        torch.tensor([done], device=self.device),
            "terminated":  torch.tensor([done], device=self.device),
        }, batch_size=[])

    def _set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)


def make_env():
    return TransformedEnv(PongEnv(device=device), StepCounter())


def run_training(seed: int) -> dict:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    critic_module = nn.Sequential(
        nn.Linear(6, 256), nn.Tanh(),
        nn.Linear(256, 256), nn.Tanh(),
        nn.Linear(256, 1)
    ).to(device)

    actor_module = nn.Sequential(
        nn.Linear(6, 256), nn.Tanh(),
        nn.Linear(256, 256), nn.Tanh(),
        nn.Linear(256, 2),
        NormalParamExtractor()
    ).to(device)

    policy_module = ProbabilisticActor(
        TensorDictModule(actor_module, in_keys=["observation"], out_keys=["loc", "scale"]),
        in_keys=["loc", "scale"],
        distribution_class=TanhNormal,
        distribution_kwargs={"low": 0., "high": 1.},
        return_log_prob=True,
    )
    value_module = TensorDictModule(
        critic_module, in_keys=["observation"], out_keys=["state_value"]
    )

    collector = Collector(
        make_env, policy_module,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        split_trajs=False,
        device=device,
    )
    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(max_size=frames_per_batch),
        sampler=SamplerWithoutReplacement(),
    )
    advantage_module = GAE(
        gamma=gamma, lmbda=lmbda, value_network=value_module,
        average_gae=True, device=device,
    )
    loss_module = ClipPPOLoss(
        actor_network=policy_module,
        critic_network=value_module,
        clip_epsilon=clip_epsilon,
        entropy_bonus=bool(entropy_eps),
        entropy_coeff=entropy_eps,
        critic_coeff=1.0,
        loss_critic_type="smooth_l1",
    )
    optim = torch.optim.Adam(loss_module.parameters(), lr)

    env = make_env()
    logs = defaultdict(list)
    pbar = tqdm(total=total_frames, desc=f"Seed {seed}")

    for i, tensordict_data in enumerate(collector):
        batch_loss_vals = []
        for _ in range(num_epochs):
            advantage_module(tensordict_data)
            data_view = tensordict_data.reshape(-1)
            replay_buffer.extend(data_view.cpu())
            for _ in range(frames_per_batch // sub_batch_size):
                subdata = replay_buffer.sample(sub_batch_size)
                loss_vals = loss_module(subdata.to(device))
                loss_value = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )
                loss_value.backward()
                torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
                optim.step()
                optim.zero_grad()
                batch_loss_vals.append(loss_vals)


        t_rewards = tensordict_data["next", "reward"].squeeze()
        t_dones   = tensordict_data["next", "done"].squeeze()

        hit_mask  = t_dones & (t_rewards > 0)
        miss_mask = t_dones & (t_rewards < 0)

        hits   = hit_mask.sum().item()
        misses = miss_mask.sum().item()

        logs["reward"].append(t_rewards.mean().item())
        logs["value_loss"].append(np.mean([lv["loss_critic"].item() for lv in batch_loss_vals]))
        logs["hit_rate"].append(hits / max(hits + misses, 1))
        logs["policy_loss"].append(
            np.mean([loss_vals["loss_objective"].item() for loss_vals in batch_loss_vals])
        )
        logs["entropy"].append(
            np.mean([loss_vals["loss_entropy"].item() for loss_vals in batch_loss_vals])
        )
        logs["eval step_count"].append(tensordict_data["step_count"].max().item())
        pbar.update(tensordict_data.numel())

    pbar.close()
    torch.save(actor_module.state_dict(), f"policy_seed{seed}.pth")
    return dict(logs)


METRICS = [
    ("policy_loss", "Policy Loss", "Frames", False),
    ("entropy",     "Entropy",     "Frames", False),
    ("reward",          "Training Reward", "Frames", False),
    ("eval step_count", "Rally Length",               "Frames", False),
    ("value_loss",    "Value Loss",    "Frames", False),
]

def get_x(key, logs, frames_per_batch):
    n = len(logs[key])
    return [i * frames_per_batch for i in range(n)]


def plot_individual(all_logs, seeds):
    """One 2×3 figure per seed."""
    for seed, logs in zip(seeds, all_logs):
        fig, axes = plt.subplots(2, 3, figsize=(18, 8))
        fig.suptitle(f"Seed {seed}", fontsize=14)
        fig.tight_layout(pad=3.0)
        for ax, (key, title, xlabel, is_eval) in zip(axes.flat, METRICS):
            x = get_x(key, logs, frames_per_batch)
            ax.plot(x, logs[key])
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            if key in ("hit_rate", "position_error"):
                ax.set_ylim(0, 1)
        plt.savefig(f"learning_curve_seed{seed}.png", dpi=150)
        plt.close(fig)
        print(f"Saved learning_curve_seed{seed}.png")


def plot_mean_std(all_logs, seeds):

    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    fig.suptitle("Mean ± Std across seeds", fontsize=14)
    fig.tight_layout(pad=3.0)


    for ax, (key, title, xlabel, is_eval) in zip(axes.flat, METRICS):
        arrays = np.array([logs[key] for logs in all_logs])
        x      = get_x(key, all_logs[0], frames_per_batch)
        mean   = arrays.mean(axis=0)
        std    = arrays.std(axis=0)

        for s_idx, (seed, run) in enumerate(zip(seeds, arrays)):
            ax.plot(x, run, color=colours[s_idx], alpha=0.3,
                    linewidth=1, label=f"seed {seed}")

        ax.plot(x, mean, color="black", linewidth=2, label="mean")
        ax.fill_between(x, mean - std, mean + std, color="black", alpha=0.15)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        if key in ("hit_rate", "position_error"):
            ax.set_ylim(0, 1)
        ax.legend(fontsize=7)

    for ax in axes.flat[len(METRICS):]:
        ax.set_visible(False)


SEEDS = [0]

if __name__ == "__main__":
    all_logs = []
    for seed in SEEDS:
        print(f"\n{'='*50}\nRunning seed {seed}\n{'='*50}")
        logs = run_training(seed)
        all_logs.append(logs)

    plot_individual(all_logs, SEEDS)
    plot_mean_std(all_logs, SEEDS)
