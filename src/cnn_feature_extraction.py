
from pathlib import Path
import time
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "lfw_faces.npz"
OUTPUT_PATH = ROOT / "data" / "processed" / "lfw_embeddings.npz"

# Use the GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load original face images and labels
data = np.load(DATA_PATH, allow_pickle=True)
images = data["images"]
labels = data["labels"]
names = data["names"]

print("Images:", images.shape)
print("Identities:", len(np.unique(labels)))

# FaceNet expects 160x160 RGB images with values approximately in [-1, 1].
# LFW images are grayscale, so repeat the grayscale channel three times.
x = torch.from_numpy(images.astype(np.float32)).unsqueeze(1)
x = x.repeat(1, 3, 1, 1)

# Resize and normalize
x = torch.nn.functional.interpolate(
    x, size=(160, 160), mode="bilinear", align_corners=False
)
x = (x - 0.5) / 0.5

dataset = TensorDataset(x)
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

# Load pretrained FaceNet model
model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

embeddings = []
start = time.time()

with torch.no_grad():
    for (batch,) in loader:
        batch = batch.to(device)
        output = model(batch)
        embeddings.append(output.cpu().numpy())

embeddings = np.concatenate(embeddings, axis=0)

# L2-normalize embeddings
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings = embeddings / np.maximum(norms, 1e-12)

# Save features and labels
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    OUTPUT_PATH,
    embeddings=embeddings.astype(np.float32),
    labels=labels,
    names=names,
)

print("\n--- CNN FEATURE EXTRACTION COMPLETE ---")
print("Embedding shape:", embeddings.shape)
print(f"Elapsed time: {time.time() - start:.2f} seconds")
print("Saved to:", OUTPUT_PATH)
