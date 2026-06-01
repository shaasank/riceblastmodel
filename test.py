import onnxruntime as ort
import numpy as np
from PIL import Image
import torchvision.transforms as T

IMG_SIZE = 224
MODEL_PATH = "leaf_classifier.onnx"
CLASS_NAMES = ['severity_0', 'severity_1', 'severity_3', 'severity_5', 'severity_7', 'severity_9', 'unknown']

def preprocess_image(img_path):
    image = Image.open(img_path).convert('RGB')
    transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    tensor = transform(image)
    return tensor.unsqueeze(0).numpy()

def predict(img_path):
    session = ort.InferenceSession(MODEL_PATH)
    input_data = preprocess_image(img_path)
    outputs = session.run(None, {'image': input_data})
    pred = np.argmax(outputs[0], axis=1)[0]
    print(f"Predicted class: {CLASS_NAMES[pred]}")

if __name__ == "__main__":
    img_path = ""  # Change to your image path
    predict(img_path)