
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from collections import Counter

# Project directories
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading/loading the LFW face dataset...")
print("The first run may take some time.")

# Keep identities with at least 20 available images
faces = fetch_lfw_people(
    min_faces_per_person=20,
    resize=0.5,
    color=False
)

X = faces.images
y = faces.target
names = faces.target_names

print("\nDataset loaded successfully!")
print("Number of images:", len(X))
print("Number of identities:", len(names))
print("Image dimensions:", X.shape[1:])
print("Feature count per flattened image:", X.shape[1] * X.shape[2])

# Save images, labels, and identity names
np.savez_compressed(
    DATA_DIR / "lfw_faces.npz",
    images=X.astype(np.float32),
    labels=y,
    names=names
)

# Display the number of images per identity
counts = Counter(y)
print("\nImages per identity:")
for identity, count in sorted(counts.items()):
    print(f"{names[identity]}: {count}")

# Display sample images
fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i, ax in enumerate(axes.flat):
    ax.imshow(X[i], cmap="gray")
    ax.set_title(names[y[i]])
    ax.axis("off")

plt.tight_layout()
plt.show()

print("\nDataset saved to:", DATA_DIR / "lfw_faces.npz")
