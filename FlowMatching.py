import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from Utilities import save_model, load_latest_checkpoint


# ============================================================
# Sinusoidal Time Embedding
# ============================================================
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -torch.arange(half, device=device) * torch.log(torch.tensor(10000.0)) / (half - 1)
        )
        args = 1000 * t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


# ============================================================
# Conditional Flow Matching Network
# ============================================================
class ConditionalFlow(nn.Module):
    def __init__(self, dim, n_classes=10, hidden_dim = 1024, emb_dim=128):
        super().__init__()
        self.label_emb = nn.Embedding(n_classes, emb_dim)
        self.time_emb = TimeEmbedding(emb_dim)
        self.net = nn.Sequential(
            nn.Linear(dim + 2 * emb_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x, t, y):
        y_emb = self.label_emb(y)
        t_emb = self.time_emb(t)
        xty = torch.cat([x, y_emb, t_emb], dim=1)
        return self.net(xty)
    
    @torch.no_grad()
    def sample(self, y, n_steps=100):
        """
        Integrate the ODE dx/dt = v(x, t, y) from t=0 to t=1 
        using a 2nd-order Runge-Kutta (RK2) solver.
        """
        self.eval()

        device = next(self.parameters()).device
        y = y.to(device)
        
        n_samples = y.shape[0]
        # Initialize noise on the correct device
        x = torch.randn(n_samples, self.net[-1].out_features, device=device)
        
        # Define the time steps
        ts = torch.linspace(0, 1, n_steps, device=device)
        dt = ts[1] - ts[0]

        # Loop through the time steps to solve the ODE
        for t in ts[:-1]: # Iterate up to the second-to-last time step
            # Create a batch of current times
            t_batch = t.expand(n_samples)

            # --- RK2 (Midpoint Method) Steps ---
            
            # 1. Calculate k1: The slope at the current point (x_t, t)
            k1 = self(x, t_batch, y)
            
            # 2. Estimate the point at the midpoint in time (t + dt/2)
            # using the initial slope k1
            x_mid = x + k1 * dt / 2
            t_mid = t + dt / 2
            
            # 3. Calculate k2: The more accurate slope at the midpoint (x_mid, t_mid)
            k2 = self(x_mid, t_mid.expand(n_samples), y)
            
            # 4. Update x using the midpoint slope k2 for the full step dt
            x = x + k2 * dt
            # --- End of RK2 Steps ---

        return x


# ============================================================
# Flow Matching Trainer (with Stochastic Flow Matching)
# ============================================================
class FlowMatchingTrainer:
    def __init__(
        self,
        model,
        dataloader,
        lr=1e-3,
        epochs=1000,
        beta=0.1,   # stochastic flow noise scale
        device=None,
    ):
        self.model = model
        self.dataloader = dataloader
        self.epochs = epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.beta = beta

        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        self.scaler = torch.amp.GradScaler(self.device, enabled=(self.device == "cuda"))

        self.model.to(self.device)

    def train(self):
        min_loss = 1
        start_epoch = load_latest_checkpoint(self.model, self.optimizer, self.scaler, self.scheduler, folder="FlowMatching/checkpoints", device=self.device)

        for epoch in range(start_epoch, self.epochs + 1):
            total_loss = 0.0
            for x1, y in self.dataloader:
                x1 = x1.view(x1.size(0), -1).to(self.device)
                y = y.to(self.device)

                # noise and interpolation parameters
                x0 = torch.randn_like(x1)
                t = torch.rand(x1.size(0), device=self.device)
                eps = torch.randn_like(x1)

                sigma_t = self.beta * t * (1 - t)
                sigma_t_prime = self.beta * (1 - 2 * t)

                x_t = (1 - t).unsqueeze(1) * x0 + t.unsqueeze(1) * x1 + sigma_t.unsqueeze(1) * eps
                v_target = (x1 - x0) + sigma_t_prime.unsqueeze(1) * eps

                self.optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(self.device, enabled=(self.device == "cuda")):
                    v_pred = self.model(x_t, t, y)
                    loss = torch.mean((v_pred - v_target) ** 2)

                self.scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                total_loss += loss.item() * x1.size(0)

            self.scheduler.step()
            avg_loss = total_loss / len(self.dataloader.dataset)
            print(f"Epoch [{epoch}/{self.epochs}]  Loss: {avg_loss:.6f}")

            if epoch % 10 == 0 or epoch == self.epochs:
                save_model(self.model, self.optimizer, epoch, self.scaler, self.scheduler, folder="FlowMatching/checkpoints")

            if avg_loss < min_loss:
                min_loss = avg_loss
                save_model(self.model, self.optimizer, epoch, self.scaler, self.scheduler, folder="FlowMatching/best")


# ============================================================
# Utility for visualization
# ============================================================
def show_samples(samples, x=4, y=4, title="Generated Samples"):
    samples = samples.cpu().view(-1, 1, 28, 28)
    grid = torch.cat([torch.cat([samples[i * x + j] for j in range(x)], dim=2) for i in range(y)], dim=1)
    plt.imshow((grid.squeeze() + 1) / 2, cmap="gray")
    plt.axis("off")
    plt.title(title)
    plt.show()


# ============================================================
# Main entry point
# ============================================================
def main():
    # --- Config ---
    batch_size = 1024
    epochs = 200
    lr = 1e-3
    beta = 0.1
    latent_dim = 28 * 28
    emb_dim = 128
    n_classes = 10
    hidden_dim=1024

    # --- Data ---
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: 2 * x - 1),
    ])
    train_loader = DataLoader(
        datasets.MNIST(root="./data", train=True, download=True, transform=transform),
        batch_size=batch_size, shuffle=True
    )

    # --- Model and Trainer ---
    model = ConditionalFlow(latent_dim, hidden_dim=hidden_dim,n_classes=n_classes, emb_dim=emb_dim)
    trainer = FlowMatchingTrainer(model, train_loader, lr=lr, epochs=epochs, beta=beta)

    # --- Train ---
    trainer.train()

    # --- Sample (digit '3') ---
    y = torch.full((16,), 3, dtype=torch.long, device=trainer.device)
    samples = model.sample(y, n_steps=100)
    show_samples(samples, title="Generated digit '3'")

    y = torch.arange(0, 50, dtype=torch.long, device=trainer.device) % 10
    samples = model.sample(y, n_steps=100)
    show_samples(samples, 10, 5, title="Numbers")


if __name__ == "__main__":
    main()
