import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


# =========================
# Constants
# =========================

IMAGE_SIZE = 224

BATCH_SIZE = 128 if torch.cuda.is_available() else 64

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


# =========================
# Transforms
# =========================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        CIFAR10_MEAN,
        CIFAR10_STD
    )
])


validation_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        CIFAR10_MEAN,
        CIFAR10_STD
    )
])


# =========================
# DataLoaders
# =========================

def get_dataloaders():

    print("Loading CIFAR-10 dataset...", flush=True)

    full_train_dataset = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=train_transform
    )

    print("Creating training dataset...", flush=True)

    # Use only 20,000 images for faster training
    train_dataset, _ = random_split(
        full_train_dataset,
        [
            20000,
            len(full_train_dataset) - 20000
        ],
        generator=torch.Generator().manual_seed(42)
    )

    print("Creating validation dataset...", flush=True)

    full_validation_dataset = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=validation_transform
    )

    _, validation_dataset = random_split(
        full_validation_dataset,
        [45000, 5000],
        generator=torch.Generator().manual_seed(42)
    )

    print("Loading test dataset...", flush=True)

    test_dataset = datasets.CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=validation_transform
    )

    use_cuda = torch.cuda.is_available()

    # num_workers=0 is more reliable on Windows
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda
    )

    print("DataLoaders created successfully.", flush=True)

    return (
        train_loader,
        validation_loader,
        test_loader
    )


# =========================
# CIFAR-10 Classes
# =========================

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]