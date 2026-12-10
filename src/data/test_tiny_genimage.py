
from datasets import load_dataset

print("Connecting to Tiny-GenImage...")

dataset = load_dataset(
    "TheKernel01/Tiny-GenImage",
    split="train",
    streaming=True
)

print("\nConnection successful!")

# Read the dataset's actual label definitions
label_feature = dataset.features["label"]
generator_feature = dataset.features["generator"]

for index, item in enumerate(dataset):

    label = label_feature.int2str(item["label"])
    generator = generator_feature.int2str(item["generator"])

    print("\nImage:", index + 1)
    print("Class:", label)
    print("Generator:", generator)
    print("Dimensions:", item["image"].size)

    if index == 4:
        break

print("\nTest completed!")
