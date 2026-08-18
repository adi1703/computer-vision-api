import os
import torch
import torch.nn as nn
import torch.optim as optim

from data_pipeline import get_dataloaders
from model import create_model


# =========================
# Configuration
# =========================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 3
LEARNING_RATE = 0.001

MODEL_DIR = "model"
MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model.pth"
)


# =========================
# Training
# =========================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    print("Starting training batches...", flush=True)

    for batch_number, (images, labels) in enumerate(loader):

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(
            outputs,
            1
        )

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

        if (batch_number + 1) % 20 == 0:

            print(
                f"Batch {batch_number + 1}/{len(loader)}",
                flush=True
            )

    epoch_loss = (
        running_loss / len(loader)
    )

    epoch_accuracy = (
        100 * correct / total
    )

    return epoch_loss, epoch_accuracy


# =========================
# Validation
# =========================

def validate(
    model,
    loader,
    criterion
):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    print("Starting validation...", flush=True)

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += loss.item()

            _, predicted = torch.max(
                outputs,
                1
            )

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

    validation_loss = (
        running_loss / len(loader)
    )

    validation_accuracy = (
        100 * correct / total
    )

    return (
        validation_loss,
        validation_accuracy
    )


# =========================
# Main
# =========================

def main():

    print(
        f"Using device: {DEVICE}",
        flush=True
    )

    print(
        "Loading data...",
        flush=True
    )

    train_loader, validation_loader, _ = (
        get_dataloaders()
    )

    print(
        "Data loaded successfully.",
        flush=True
    )

    print(
        "Creating ResNet18 model...",
        flush=True
    )

    model = create_model(
        num_classes=10
    )

    print(
        "Model created.",
        flush=True
    )

    model = model.to(DEVICE)

    print(
        "Freezing ResNet18 feature extractor...",
        flush=True
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.fc.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_accuracy = 0.0

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    print(
        "Starting training...",
        flush=True
    )

    for epoch in range(EPOCHS):

        print(
            f"\n========== Epoch {epoch + 1}/{EPOCHS} ==========",
            flush=True
        )

        train_loss, train_accuracy = (
            train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer
            )
        )

        validation_loss, validation_accuracy = (
            validate(
                model,
                validation_loader,
                criterion
            )
        )

        print(
            f"Train Loss: {train_loss:.4f}",
            flush=True
        )

        print(
            f"Train Accuracy: {train_accuracy:.2f}%",
            flush=True
        )

        print(
            f"Validation Loss: {validation_loss:.4f}",
            flush=True
        )

        print(
            f"Validation Accuracy: {validation_accuracy:.2f}%",
            flush=True
        )

        if validation_accuracy > best_validation_accuracy:

            best_validation_accuracy = (
                validation_accuracy
            )

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print(
                f"✓ Best model saved: "
                f"{best_validation_accuracy:.2f}%",
                flush=True
            )

    print(
        "\nTraining completed.",
        flush=True
    )

    print(
        f"Best validation accuracy: "
        f"{best_validation_accuracy:.2f}%",
        flush=True
    )

    print(
        f"Model saved at: {MODEL_PATH}",
        flush=True
    )


if __name__ == "__main__":
    main()