
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from rag import retrieve_information


# Device
device = torch.device("cpu")


# Load class names
classes = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus"
]


# Recreate MobileNetV2
model = models.mobilenet_v2(weights=None)

model.classifier[1] = nn.Linear(
    model.last_channel,
    len(classes)
)


# Load trained weights
model.load_state_dict(
    torch.load("../best_mobilenetv2.pth", map_location=device)
)

model.to(device)
model.eval()


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Predict disease and retrieve information
def analyze_leaf(image_path):

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_index = torch.max(probabilities, 1)

    disease = classes[predicted_index.item()]

    results = retrieve_information(disease.replace("Tomato___", "").replace("_", " "))

    return disease, confidence.item(), results


# Test
if __name__ == "__main__":

    image_path = "../test_leaf.png"

    disease, confidence, results = analyze_leaf(image_path)

    print("\nPredicted disease:", disease)
    print("Confidence:", round(confidence * 100, 2), "%")

    print("\nRetrieved information:")

    for result in results[:1]:
        print(result["information"])
