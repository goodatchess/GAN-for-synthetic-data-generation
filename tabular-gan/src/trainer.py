"""
trainer.py — WGAN-GP training loop for conditional tabular GAN.

WGAN-GP recap:
  Critic loss  = E[C(fake)] - E[C(real)] + λ * gradient_penalty
  Generator loss = -E[C(fake)]
  Gradient penalty enforces ||∇C(x_hat)||_2 ≈ 1  (Lipschitz constraint)

Training schedule:
  - Train critic N_CRITIC times per generator step (default 5)
  - This is required by WGAN theory for stable Wasserstein estimation
"""

import torch
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

from src.models import Generator, Critic


class WGANGPTrainer:
    def __init__(
        self,
        input_dim: int,
        condition_dim: int,
        noise_dim: int = 128,
        hidden_dims: tuple = (256, 256),
        lr: float = 1e-4,
        beta1: float = 0.5,
        beta2: float = 0.9,
        lambda_gp: float = 10.0,
        n_critic: int = 5,
        device: str = None,
    ):
        """
        Args:
            input_dim:     encoded feature width (from preprocessor.input_dim)
            condition_dim: number of unique classes (one-hot size)
            noise_dim:     latent noise vector size
            hidden_dims:   hidden layer sizes for G and C
            lr:            learning rate (same for G and C in WGAN-GP)
            beta1/beta2:   Adam betas — WGAN-GP paper uses (0.5, 0.9)
            lambda_gp:     gradient penalty weight (10 is standard)
            n_critic:      critic updates per generator update
            device:        'cuda', 'mps', or 'cpu' — auto-detected if None
        """
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        print(f"[Trainer] Using device: {self.device}")

        self.noise_dim = noise_dim
        self.condition_dim = condition_dim
        self.lambda_gp = lambda_gp
        self.n_critic = n_critic

        self.G = Generator(noise_dim, condition_dim, input_dim, hidden_dims).to(self.device)
        self.C = Critic(input_dim, condition_dim, hidden_dims).to(self.device)

        self.opt_G = optim.Adam(self.G.parameters(), lr=lr, betas=(beta1, beta2))
        self.opt_C = optim.Adam(self.C.parameters(), lr=lr, betas=(beta1, beta2))

        self.g_losses: list = []
        self.c_losses: list = []
        self.w_distances: list = []

    # ──────────────────────────────────────────────────────────────────────────
    # Gradient Penalty
    # ──────────────────────────────────────────────────────────────────────────

    def _gradient_penalty(
        self,
        real: torch.Tensor,
        fake: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes WGAN-GP gradient penalty.
        Interpolates between real and fake, checks gradient norm at midpoint.
        """
        batch_size = real.size(0)
        alpha = torch.rand(batch_size, 1, device=self.device).expand_as(real)
        interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)

        critic_interpolated = self.C(interpolated, cond)
        gradients = torch.autograd.grad(
            outputs=critic_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(critic_interpolated),
            create_graph=True,
            retain_graph=True,
        )[0]

        gradient_norm = gradients.view(batch_size, -1).norm(2, dim=1)
        penalty = ((gradient_norm - 1) ** 2).mean()
        return penalty

    # ──────────────────────────────────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────────────────────────────────

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 300,
        batch_size: int = 256,
        log_every: int = 10,
    ):
        """
        Train the WGAN-GP.

        Args:
            X:          encoded feature array (from preprocessor.fit_transform)
            y:          integer class labels (0, 1, 2, ...)
            epochs:     number of full passes over data
            batch_size: mini-batch size
            log_every:  print losses every N epochs
        """
        n_classes = self.condition_dim
        X_tensor = torch.FloatTensor(X)
        y_onehot = torch.FloatTensor(np.eye(n_classes)[y.astype(int)])

        dataset = TensorDataset(X_tensor, y_onehot)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

        for epoch in range(1, epochs + 1):
            epoch_c_loss = 0.0
            epoch_g_loss = 0.0
            epoch_w_dist = 0.0
            steps = 0

            for real_x, real_cond in loader:
                real_x = real_x.to(self.device)
                real_cond = real_cond.to(self.device)
                bsz = real_x.size(0)

                # ── Train Critic (n_critic times) ──────────────────────────────
                for _ in range(self.n_critic):
                    z = torch.randn(bsz, self.noise_dim, device=self.device)
                    fake_x = self.G(z, real_cond).detach()

                    real_score = self.C(real_x, real_cond)
                    fake_score = self.C(fake_x, real_cond)
                    gp = self._gradient_penalty(real_x, fake_x, real_cond)

                    c_loss = fake_score.mean() - real_score.mean() + self.lambda_gp * gp
                    w_dist = real_score.mean() - fake_score.mean()

                    self.opt_C.zero_grad()
                    c_loss.backward()
                    self.opt_C.step()

                # ── Train Generator (once) ─────────────────────────────────────
                z = torch.randn(bsz, self.noise_dim, device=self.device)
                fake_x = self.G(z, real_cond)
                g_loss = -self.C(fake_x, real_cond).mean()

                self.opt_G.zero_grad()
                g_loss.backward()
                self.opt_G.step()

                epoch_c_loss += c_loss.item()
                epoch_g_loss += g_loss.item()
                epoch_w_dist += w_dist.item()
                steps += 1

            avg_c = epoch_c_loss / steps
            avg_g = epoch_g_loss / steps
            avg_w = epoch_w_dist / steps

            self.c_losses.append(avg_c)
            self.g_losses.append(avg_g)
            self.w_distances.append(avg_w)

            if epoch % log_every == 0 or epoch == 1:
                print(
                    f"Epoch [{epoch:>4}/{epochs}] "
                    f"C Loss: {avg_c:+.4f}  "
                    f"G Loss: {avg_g:+.4f}  "
                    f"W-Dist: {avg_w:.4f}"
                )

        print("\n[Trainer] Training complete.")

    # ──────────────────────────────────────────────────────────────────────────
    # Generation
    # ──────────────────────────────────────────────────────────────────────────

    def generate(self, n: int, class_label: int) -> np.ndarray:
        """
        Generate n synthetic rows for a given class label.

        Args:
            n:           number of rows to generate
            class_label: integer class index to condition on

        Returns:
            numpy array of shape (n, input_dim)
        """
        self.G.eval()
        with torch.no_grad():
            z = torch.randn(n, self.noise_dim, device=self.device)
            cond = torch.FloatTensor(
                np.eye(self.condition_dim)[[class_label] * n]
            ).to(self.device)
            fake = self.G(z, cond).cpu().numpy()
        self.G.train()
        return fake

    def save(self, path: str):
        """Save model weights."""
        torch.save(
            {"G": self.G.state_dict(), "C": self.C.state_dict()},
            path,
        )
        print(f"[Trainer] Model saved → {path}")

    def load(self, path: str):
        """Load model weights."""
        ckpt = torch.load(path, map_location=self.device)
        self.G.load_state_dict(ckpt["G"])
        self.C.load_state_dict(ckpt["C"])
        print(f"[Trainer] Model loaded ← {path}")
