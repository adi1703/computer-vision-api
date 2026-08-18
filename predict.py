import torch
from PIL import Image
from torchvision import transforms

from model import create_model
from data_pipeline import CIFAR10_MEAN, CIFAR10_STD, CLASS_NAMES


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "model/best_model.pth"


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
])


def load_model():

    model = create_model(num_classes=10)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(state_dict)

    model = model.to(DEVICE)

    model.eval()

    return model


model = load_model()


def predict_image(image: Image.Image):

    image_tensor = transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = CLASS_NAMES[predicted_index.item()]

    return {
        "class": predicted_class,
        "confidence": round(confidence.item(), 4)
    }