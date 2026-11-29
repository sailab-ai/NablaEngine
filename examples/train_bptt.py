"""Train a policy by backpropagation through time through the engine: an nablaengine.envs task (DeepMind Control
Suite) and a small MLP policy in PyTorch, on a CUDA GPU or, on an Apple silicon Mac, the Metal backend (CPU tensors)."""
import argparse
import json
import time

import torch

from nablaengine import envs
from nablaengine.envs.env import TaskState

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="cartpole-balance")
ap.add_argument("--horizon", type=int, default=128, help="control steps per window (the backpropagation's length)")
ap.add_argument("--worlds", type=int, default=256)
ap.add_argument("--updates", type=int, default=300)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--save", default=None, help="save the policy (torch.save of the module) to this file")
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(a.seed)
t0 = time.time()
task = envs.make(a.task, backend="torch", device=dev)
gen = torch.Generator(device=dev).manual_seed(a.seed)
state = task.reset(gen, a.worlds)
print(json.dumps(dict(task=a.task, device=str(dev), worlds=a.worlds, horizon=a.horizon,
                      make_s=round(time.time() - t0, 1))), flush=True)

policy = torch.nn.Sequential(torch.nn.Linear(task.obs_dim, 128), torch.nn.Tanh(), torch.nn.Linear(128, 128),
                             torch.nn.Tanh(), torch.nn.Linear(128, task.nu), torch.nn.Tanh()).to(dev)
opt = torch.optim.Adam(policy.parameters(), lr=a.lr)


def detached(s):
    d = lambda x: x.detach() if torch.is_tensor(x) else x
    return TaskState(d(s.qpos), d(s.qvel), d(s.warm), s.t, {k: d(v) for k, v in s.aux.items()})


@torch.no_grad()
def evaluate(n=64):
    """Mean episode return (sum of the rewards over the task's time limit) from n fresh resets."""
    s, ret = task.reset(torch.Generator(device=dev).manual_seed(123), n), 0.0
    for _ in range(task.time_limit):
        act = policy(task.obs(s))
        s2 = task.step(s, act)
        ret = ret + task.reward(s2, act, s)[0]
        s = s2
    return float(ret.mean())


t_train = 0.0
for u in range(1, a.updates + 1):
    t1 = time.time()
    s, rewards = detached(state), []
    for _ in range(a.horizon):
        act = policy(task.obs(s))
        s2 = task.step(s, act)
        rewards.append(task.reward(s2, act, s)[0])
        s = s2
    loss = -torch.stack(rewards).mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()
    state = task.where(task.truncated(s), task.reset(gen, a.worlds), s)
    t_train += time.time() - t1
    if u % a.eval_every == 0 or u == a.updates:
        print(json.dumps(dict(update=u, window_reward=round(-float(loss.detach()), 4), episode_return=round(evaluate(), 1),
                              train_s=round(t_train, 1))), flush=True)

if a.save:
    torch.save(policy, a.save)

try:
    import numpy as np
    from dm_control import suite
except ImportError:
    print("dm_control not installed: no evaluation in dm_control")
else:
    domain, name = a.task.split("-", 1)
    rets = []
    for ep in range(10):
        env = suite.load(domain, name, task_kwargs={"random": ep})
        ts, ret = env.reset(), 0.0
        while not ts.last():
            obs = np.concatenate([np.asarray(v, np.float32).ravel() for v in ts.observation.values()])
            with torch.no_grad():
                ts = env.step(policy(torch.as_tensor(obs, device=dev)[None])[0].cpu().numpy())
            ret += ts.reward
        rets.append(float(ret))
    print(json.dumps(dict(dm_control_returns=[round(r, 1) for r in rets], mean=round(float(np.mean(rets)), 1))))
