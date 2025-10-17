import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from Utilities import save_model, load_model, load_latest_checkpoint
from Ham10000Dataset import get_ham10000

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

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, n_classes, emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.act1 = nn.GELU()
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.act2 = nn.GELU()

        # Linear layers to project time and label embeddings to the channel dimension
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        self.label_proj = nn.Linear(emb_dim, out_channels)

    def forward(self, x, t_emb, y_emb):
        # Project embeddings and add them to the feature map
        t_proj = self.time_proj(t_emb)[:, :, None, None]
        y_proj = self.label_proj(y_emb)[:, :, None, None]
        
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)

        # Add the projected embeddings after the first activation
        x = x + t_proj + y_proj

        x = self.conv2(x)
        x = self.norm2(x)
        x = self.act2(x)
        return x

# ============================================================
# Conditional Flow Matching Network using MLP
# ============================================================
class MLPFlow(nn.Module):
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
# Conditional Flow Matching Network using UNET
# ============================================================
class UNetFlow(nn.Module):
    def __init__(self, in_channels=1, model_channels=64, n_classes=10, emb_dim=128):
        super().__init__()
        
        self.label_emb = nn.Embedding(n_classes, emb_dim)
        self.time_emb = TimeEmbedding(emb_dim)
        mc = model_channels

        # Encoder (Downsampling path)
        self.initial_conv = nn.Conv2d(in_channels, mc, kernel_size=3, padding=1)
        self.down1 = ConvBlock(mc, mc, emb_dim, n_classes, emb_dim)
        self.down2 = ConvBlock(mc, mc * 2, emb_dim, n_classes, emb_dim)
        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(mc * 2, mc * 4, emb_dim, n_classes, emb_dim)

        # Decoder (Upsampling path)
        self.up_conv1 = nn.ConvTranspose2d(mc * 4, mc * 2, kernel_size=2, stride=2)
        self.up1 = ConvBlock(mc * 4, mc * 2, emb_dim, n_classes, emb_dim) # mc*4 because of skip connection
        
        self.up_conv2 = nn.ConvTranspose2d(mc * 2, mc, kernel_size=2, stride=2)
        self.up2 = ConvBlock(mc * 2, mc, emb_dim, n_classes, emb_dim) # mc*2 because of skip connection
        
        # Final output layer
        self.output = nn.Conv2d(mc, in_channels, kernel_size=1)

    def forward(self, x, t, y):
        # 1. Get embeddings
        y_emb = self.label_emb(y)
        t_emb = self.time_emb(t)
        
        # 2. Encoder
        x1 = self.initial_conv(x)
        x2 = self.down1(x1, t_emb, y_emb)
        x3 = self.down2(self.pool(x2), t_emb, y_emb)

        # 3. Bottleneck
        x_bottle = self.bottleneck(self.pool(x3), t_emb, y_emb)

        # 4. Decoder with skip connections
        x_up1 = self.up_conv1(x_bottle)
        x_up1 = torch.cat([x_up1, x3], dim=1) # Skip connection
        x_up1 = self.up1(x_up1, t_emb, y_emb)

        x_up2 = self.up_conv2(x_up1)
        x_up2 = torch.cat([x_up2, x2], dim=1) # Skip connection
        x_up2 = self.up2(x_up2, t_emb, y_emb)

        return self.output(x_up2)

    @torch.no_grad()
    def sample(self, y, n_steps=100, image_size=(1, 28, 28)):
        self.eval()
        device = next(self.parameters()).device
        y = y.to(device)
        n_samples = y.shape[0]

        x = torch.randn(n_samples, *image_size, device=device)
        
        ts = torch.linspace(0, 1, n_steps, device=device)
        dt = ts[1] - ts[0]

        for t in ts[:-1]:
            t_batch = t.expand(n_samples)
            # Using the RK2 solver from the previous answer
            k1 = self(x, t_batch, y)
            x_mid = x + k1 * dt / 2
            t_mid = t + dt / 2
            k2 = self(x_mid, t_mid.expand(n_samples), y)
            x = x + k2 * dt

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
        checkpointFolder="checkpoints"
    ):
        self.model = model
        self.dataloader = dataloader
        self.epochs = epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.beta = beta
        self.checkpointFolder = checkpointFolder

        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
        self.scaler = torch.amp.GradScaler(self.device, enabled=(self.device == "cuda"))

        self.model.to(self.device)

    def train(self):
        min_loss = 1
        start_epoch = load_latest_checkpoint(self.model, self.optimizer, self.scaler, self.scheduler, folder=f"{self.checkpointFolder}/checkpoints", device=self.device)

        for epoch in range(start_epoch, self.epochs):
            total_loss = 0.0
            for x1, y in self.dataloader:
                x1 = x1.to(self.device)
                y = y.to(self.device)

                # noise and interpolation parameters
                x0 = torch.randn_like(x1)
                t = torch.rand(x1.size(0), device=self.device)
                eps = torch.randn_like(x1)

                sigma_t = self.beta * t * (1 - t)
                sigma_t_prime = self.beta * (1 - 2 * t)

                # Reshape t, sigma_t, and sigma_t_prime to [Batch, 1, 1, 1] for broadcasting
                t_reshaped = t.view(-1, 1, 1, 1)
                sigma_t_reshaped = sigma_t.view(-1, 1, 1, 1)
                sigma_t_prime_reshaped = sigma_t_prime.view(-1, 1, 1, 1)

                # Now the element-wise multiplication works correctly
                x_t = (1 - t_reshaped) * x0 + t_reshaped * x1 + sigma_t_reshaped * eps
                v_target = (x1 - x0) + sigma_t_prime_reshaped * eps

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
            print(f"Epoch [{epoch+1}/{self.epochs}]  Loss: {avg_loss:.6f}")

            if (epoch + 1) % 5 == 0 or epoch + 1 == self.epochs:
                save_model(self.model, self.optimizer, epoch + 1, self.scaler, self.scheduler, folder=f"{self.checkpointFolder}/checkpoints")

            if avg_loss < min_loss:
                min_loss = avg_loss
                save_model(self.model, self.optimizer, epoch + 1, self.scaler, self.scheduler, folder=f"{self.checkpointFolder}/best")


# ============================================================
# Utility for visualization
# ============================================================
def show_samples(samples, x=4, y=4, title="Generated Samples", channels=3, img_size=64):
    """
    Display a grid of generated samples.
    
    Args:
        samples (Tensor): batch of images (B, C, H, W)
        x (int): number of images per row
        y (int): number of rows
        title (str): title for the figure
        channels (int): number of channels (1 for MNIST, 3 for HAM10000)
        img_size (int): height/width of each image
    """
    samples = samples.detach().cpu().view(-1, channels, img_size, img_size)
    
    grid_rows = []
    for i in range(y):
        row = torch.cat([samples[i * x + j] for j in range(x)], dim=2)
        grid_rows.append(row)
    grid = torch.cat(grid_rows, dim=1)

    # Permute for matplotlib: (C, H, W) → (H, W, C)
    grid = (grid.permute(1, 2, 0) + 1) / 2  # normalize from [-1, 1] to [0, 1]

    if channels == 1:
        plt.imshow(grid.squeeze(), cmap="gray")
    else:
        plt.imshow(grid)

    plt.axis("off")
    plt.title(title)
    plt.show()

def TestMNIST(modelPath = "Models/UNetMNIST/best/flowmatch_epoch60.pth"):
    emb_dim = 128
    n_classes = 10
    in_channels = 1
    model_channels = 64
    device = "cuda"

    model = UNetFlow(in_channels=in_channels, model_channels=model_channels, n_classes=n_classes, emb_dim=emb_dim)
    load_model(model, modelPath)
    
    y = torch.arange(0, 100, dtype=torch.long, device=device) % 10
    samples = model.sample(y, n_steps=100)
    show_samples(samples, 10, 10, title="Números", channels=1, img_size=28)

def TestHAM(modelPath = "Models/UNetHAM/best/flowmatch_epoch58.pth"):
    emb_dim = 3 * 600 * 450 
    n_classes = 7 
    in_channels = 3 
    model_channels = 8 
    size = 64
    device = "cuda"

    model = UNetFlow(in_channels=in_channels, model_channels=model_channels, n_classes=n_classes, emb_dim=emb_dim)
    load_model(model, modelPath)

    y = torch.arange(0, 70, dtype=torch.long, device=device) % 7
    samples = model.sample(y, n_steps=100, image_size=(3, size, size))
    show_samples(samples, 7, 10, title="Amostras", img_size=size)


def TrainMNIST():
    batch_size = 128
    epochs = 60
    lr = 1e-3
    beta = 0.1
    emb_dim = 128
    n_classes = 10
    in_channels = 1
    model_channels = 64
    checkpointFolder = "Models/UNetMNIST"

    # --- Data ---
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: 2 * x - 1),
    ])

    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)

    train_loader = DataLoader(
        dataset,
        batch_size=batch_size, shuffle=True
    )

    # --- Model and Trainer ---
    model = UNetFlow(in_channels=in_channels, model_channels=model_channels, n_classes=n_classes, emb_dim=emb_dim)
    trainer = FlowMatchingTrainer(model, train_loader, lr=lr, epochs=epochs, beta=beta, checkpointFolder=checkpointFolder)

    # --- Train ---
    trainer.train()


def TrainHAM():
    batch_size = 32
    epochs = 60
    lr = 1e-3
    beta = 0.1
    emb_dim = 3 * 600 * 450
    n_classes = 7 
    in_channels = 3
    model_channels = 8
    checkpointFolder = "Models/UNetHAM"

    # --- Data ---
    dataset, _ = get_ham10000("data/Ham-10000")

    train_loader = DataLoader(
        dataset,
        batch_size=batch_size, shuffle=True
    )

    # --- Model and Trainer ---
    model = UNetFlow(in_channels=in_channels, model_channels=model_channels, n_classes=n_classes, emb_dim=emb_dim)
    trainer = FlowMatchingTrainer(model, train_loader, lr=lr, epochs=epochs, checkpointFolder=checkpointFolder, beta=beta)

    # --- Train ---
    trainer.train()


# ============================================================
# Main entry point
# ============================================================    
if __name__ == "__main__":
    #TrainHAM()
    #TrainMNIST()
    #TestMNIST()
    TestHAM()