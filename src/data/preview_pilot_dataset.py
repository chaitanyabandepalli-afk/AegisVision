
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random

random.seed(42)

real_dir = Path("data/raw/real/tiny_genimage")
ai_dir = Path("data/raw/ai/tiny_genimage")

# Select 8 random real images
real_images = random.sample(
    list(real_dir.glob("*")),
    8
)

# Select 8 random AI images
ai_images = random.sample(
    list(ai_dir.glob("*")),
    8
)

fig, axes = plt.subplots(4, 4, figsize=(14, 12))

# First two rows: real images
for i, image_path in enumerate(real_images):
    image = Image.open(image_path).convert("RGB")

    ax = axes[i // 4, i % 4]
    ax.imshow(image)
    ax.set_title("REAL")
    ax.axis("off")

# Last two rows: AI images
for i, image_path in enumerate(ai_images):
    image = Image.open(image_path).convert("RGB")

    ax = axes[(i // 4) + 2, i % 4]
    ax.imshow(image)
    ax.set_title("AI GENERATED")
    ax.axis("off")

plt.suptitle(
    "AegisVision - Real vs AI Dataset Preview",
    fontsize=16
)

plt.tight_layout()

output_dir = Path("reports")
output_dir.mkdir(exist_ok=True)

plt.savefig(
    output_dir / "pilot_dataset_preview.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("Preview saved successfully!")
