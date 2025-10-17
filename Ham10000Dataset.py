import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, random_split
from torchvision import transforms

class HAM10000Dataset(Dataset):
    def __init__(self, root, transform=None):
        """
        Args:
            root (str): Path to dataset folder containing HAM10000_images/ and HAM10000_metadata.csv
            transform (callable, optional): Optional transform to be applied to images
        """
        self.root = root
        self.img_dir = os.path.join(root, "HAM10000_images")
        self.metadata = pd.read_csv(os.path.join(root, "HAM10000_metadata.csv"))
        self.transform = transform

        # Map the 7 lesion types to integers
        self.label_map = {
            'akiec': 0,  # Actinic keratoses
            'bcc': 1,    # Basal cell carcinoma
            'bkl': 2,    # Benign keratosis-like lesions
            'df': 3,     # Dermatofibroma
            'mel': 4,    # Melanoma
            'nv': 5,     # Melanocytic nevi
            'vasc': 6    # Vascular lesions
        }

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        img_path = os.path.join(self.img_dir, f"{row['image_id']}.jpg")
        image = Image.open(img_path).convert("RGB")
        label = self.label_map[row["dx"]]

        if self.transform:
            image = self.transform(image)
        return image, label


def get_ham10000(root, image_size=64):
    """
    Returns train and validation DataLoaders for HAM10000.
    Downsamples images to `image_size` (e.g. 64x64 or 128x128).
    """
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)  # scale to [-1, 1]
    ])

    dataset = HAM10000Dataset(root=root, transform=transform)
    n_train = int(0.8 * len(dataset))
    n_val = len(dataset) - n_train
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    return train_ds, val_ds
