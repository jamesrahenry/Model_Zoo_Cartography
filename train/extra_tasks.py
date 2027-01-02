"""
extra_tasks.py — the three task families added for the F5 family study.

  hier     hierarchical GMM: 10 classes, each a mixture of 4 sub-clusters; the
           label is the class only. Aggregate mean 0 and covariance I exactly.
           The sub-cluster id is known, so within-class structure has ground truth.
  teacher  x ~ N(0, I); label = argmax of a random one-hidden-layer ReLU teacher
           that reads an 8-dimensional subspace of x. Deterministic labels.
  cifar    CIFAR-10, 3072 -> dim by a seeded Gaussian projection, then ZCA fitted
           on the train split (same construction as mnist_task).

Every task has sample(n, rng) -> (x, y), torch_sampler(B, dim, device, gen) and
describe(); `seed` is the task instance.

*Written: 2027-01-01 UTC*
"""
from __future__ import annotations

import numpy as np

C = 10


class HierTask:
    n_sub, n_classes, bayes_accuracy = 4, C, 1.0   # ceiling not computed; 1.0 is an upper bound

    def __init__(self, dim: int = 256, seed: int = 0, separation: float = 3.0, sub_separation: float = 2.0):
        self.dim, self.seed, self.separation, self.sub_separation = dim, seed, separation, sub_separation
        rng = np.random.default_rng([seed, 4001])
        basis = np.linalg.qr(rng.standard_normal((dim, C * (1 + self.n_sub))))[0].T
        cls = separation * basis[:C]
        sub = sub_separation * basis[C:].reshape(C, self.n_sub, dim)
        sub = sub - sub.mean(axis=1, keepdims=True)
        raw = (cls[:, None, :] + sub).reshape(C * self.n_sub, dim)
        raw = raw - raw.mean(axis=0)
        w, v = np.linalg.eigh(np.eye(dim) + raw.T @ raw / len(raw))
        self.whiten = (v * w ** -0.5) @ v.T
        self.means = raw @ self.whiten              # [C * n_sub, dim]

    def sample_full(self, n, rng):
        """x, class label, sub-cluster id (0..C*n_sub-1)"""
        g = rng.integers(0, C * self.n_sub, size=n)
        x = self.means[g] + rng.standard_normal((n, self.dim)) @ self.whiten
        return x.astype(np.float32), (g // self.n_sub).astype(np.int64), g.astype(np.int64)

    def sample(self, n, rng):
        x, y, _ = self.sample_full(n, rng)
        return x, y

    def torch_sampler(self, B, device, gen):
        import torch
        means = torch.from_numpy(self.means).float().to(device)
        whiten = torch.from_numpy(self.whiten).float().to(device)

        def sample(n):
            g = torch.randint(len(means), (B, n), device=device, generator=gen)
            z = torch.randn(B, n, self.dim, device=device, generator=gen)
            return means[g] + z @ whiten, g // self.n_sub
        return sample

    def describe(self):
        return {"family": "hier", "n_classes": C, "n_sub": self.n_sub, "task_seed": self.seed,
                "separation": self.separation, "sub_separation": self.sub_separation}


class TeacherTask:
    n_classes, bayes_accuracy, latent, hidden = C, 1.0, 8, 64

    def __init__(self, dim: int = 256, seed: int = 0):
        self.dim, self.seed = dim, seed
        rng = np.random.default_rng([seed, 4002])
        self.P = np.linalg.qr(rng.standard_normal((dim, self.latent)))[0]
        self.W1 = rng.standard_normal((self.latent, self.hidden))
        self.W2 = rng.standard_normal((self.hidden, C))
        # centre and scale the class scores so the ten labels are roughly balanced
        s = np.maximum(rng.standard_normal((200_000, self.latent)) @ self.W1, 0) @ self.W2
        self.mu, self.sd = s.mean(0), s.std(0)

    def label(self, x):
        s = np.maximum(x @ self.P @ self.W1, 0) @ self.W2
        return ((s - self.mu) / self.sd).argmax(1).astype(np.int64)

    def sample(self, n, rng):
        x = rng.standard_normal((n, self.dim)).astype(np.float32)
        return x, self.label(x)

    def torch_sampler(self, B, device, gen):
        import torch
        P, W1, W2, mu, sd = (torch.from_numpy(a).float().to(device) for a in (self.P, self.W1, self.W2, self.mu, self.sd))

        def sample(n):
            x = torch.randn(B, n, self.dim, device=device, generator=gen)
            s = torch.relu(x @ P @ W1) @ W2
            return x, ((s - mu) / sd).argmax(2)
        return sample

    def describe(self):
        return {"family": "teacher", "n_classes": C, "latent": self.latent, "hidden": self.hidden, "task_seed": self.seed}


class CifarTask:
    n_classes, bayes_accuracy = C, 0.60            # outcome label only; no ceiling measured

    def __init__(self, dim: int = 256, seed: int = 0):
        import io
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        from PIL import Image
        self.dim, self.seed = dim, seed
        out = []
        for split in ("train", "test"):
            t = pq.read_table(hf_hub_download("uoft-cs/cifar10", f"plain_text/{split}-00000-of-00001.parquet",
                                              repo_type="dataset")).to_pydict()
            x = np.stack([np.asarray(Image.open(io.BytesIO(im["bytes"])), dtype=np.float32).reshape(-1) for im in t["img"]]) / 255.0
            out += [x, np.asarray(t["label"], dtype=np.int64)]
        xtr, self.y_train, xte, self.y_test = out
        P = (np.random.default_rng(seed).standard_normal((3072, dim)) / np.sqrt(3072)).astype(np.float32)
        mu = xtr.mean(axis=0)
        ztr = ((xtr - mu) @ P).astype(np.float64)
        w, v = np.linalg.eigh(np.cov(ztr, rowvar=False))
        zca = (v * (w + 1e-8) ** -0.5) @ v.T
        self.x_train = (ztr @ zca).astype(np.float32)
        self.x_test = (((xte - mu) @ P).astype(np.float64) @ zca).astype(np.float32)

    def sample(self, n, rng):
        i = rng.integers(0, len(self.x_train), size=n)
        return self.x_train[i], self.y_train[i]

    def sample_val(self, n, rng):
        i = rng.choice(len(self.x_test), size=min(n, len(self.x_test)), replace=False)
        return self.x_test[i], self.y_test[i]

    def torch_sampler(self, B, device, gen):
        import torch
        xtr, ytr = torch.from_numpy(self.x_train).to(device), torch.from_numpy(self.y_train).to(device)

        def sample(n):
            i = torch.randint(len(xtr), (B, n), device=device, generator=gen)
            return xtr[i], ytr[i]
        return sample

    def describe(self):
        return {"family": "cifar_whitened", "n_classes": C, "projection_seed": self.seed}


class ScatterTask(HierTask):
    """40 clusters with orthonormal means, four assigned to each class at random: the class says nothing about where a cluster is."""

    def __init__(self, dim: int = 256, seed: int = 0, separation: float = 4.0):
        self.dim, self.seed, self.separation = dim, seed, separation
        rng = np.random.default_rng([seed, 4003])
        K_ = C * self.n_sub
        raw = separation * np.linalg.qr(rng.standard_normal((dim, K_)))[0].T
        self.labels = rng.permutation(np.repeat(np.arange(C), self.n_sub))
        raw = raw - raw.mean(axis=0)
        w, v = np.linalg.eigh(np.eye(dim) + raw.T @ raw / K_)
        self.whiten = (v * w ** -0.5) @ v.T
        self.means = raw @ self.whiten

    def sample_full(self, n, rng):
        g = rng.integers(0, len(self.means), size=n)
        x = self.means[g] + rng.standard_normal((n, self.dim)) @ self.whiten
        return x.astype(np.float32), self.labels[g].astype(np.int64), g.astype(np.int64)

    def torch_sampler(self, B, device, gen):
        import torch
        means = torch.from_numpy(self.means).float().to(device)
        whiten = torch.from_numpy(self.whiten).float().to(device)
        labels = torch.from_numpy(self.labels).long().to(device)

        def sample(n):
            g = torch.randint(len(means), (B, n), device=device, generator=gen)
            z = torch.randn(B, n, self.dim, device=device, generator=gen)
            return means[g] + z @ whiten, labels[g]
        return sample

    def describe(self):
        return {"family": "scatter", "n_classes": C, "n_clusters": C * self.n_sub, "task_seed": self.seed, "separation": self.separation}


FAMILIES = {"scatter": ScatterTask, "hier": HierTask, "teacher": TeacherTask, "cifar": CifarTask}


def make_extra_task(family: str, dim: int, seed: int):
    return FAMILIES[family](dim=dim, seed=seed)
