
from datasets import load_dataset, Features, Image, Value

print("Connecting to SuSy dataset...")

# Override the label format:
# The dataset uses text labels such as "coco".
# We read them as strings instead of integer class labels.

custom_features = Features({
    "image": Image(),
    "label": Value("string")
})

dataset = load_dataset(
    "HPAI-BSC/SuSy-Dataset",
    name="susy_dataset",
    split="train",
    streaming=True,
    features=custom_features
)

print("\nDataset connection successful!")

for index, item in enumerate(dataset):
    print("\nImage number:", index + 1)
    print("Label:", item["label"])
    print("Image dimensions:", item["image"].size)

    if index == 2:
        break

print("\nTest completed!")
