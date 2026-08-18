
# 🖼️ Computer Vision Image Classification API

A production-style Computer Vision project that classifies images into the **10 CIFAR-10 classes** using a **pretrained ResNet18 model** and exposes the trained model through a **FastAPI REST API**.

The project covers the complete flow from image preprocessing and transfer learning to model inference, API serving, and Docker containerization.

---

## 🚀 Project Overview

This project takes an input image and predicts which CIFAR-10 category it belongs to.

                    Image
                      │
                      ▼
              Image Preprocessing
                      │
                      ▼
                ResNet18 Model
                      │
                      ▼
                 Prediction
                      │
              ┌───────┴────────┐
              ▼                ▼
         Class Name        Confidence
              │                │
              └───────┬────────┘
                      ▼
                 FastAPI
                      │
                      ▼
                  JSON Response
````

### Example

Input:

```text
cat.jpg
```

API response:

```json
{
  "class": "cat",
  "confidence": 0.94
}
```

---

# 🎯 Objectives

The main objectives of this project are:

* Build an image classification model using PyTorch
* Use **transfer learning with ResNet18**
* Prepare and preprocess CIFAR-10 images
* Apply data augmentation during training
* Train and validate the model
* Save the best-performing model
* Build an inference pipeline
* Expose predictions through FastAPI
* Containerize the application using Docker

---

# 🧠 Model

The project uses **ResNet18 pretrained on ImageNet**.

Instead of training the entire CNN from scratch, the pretrained ResNet18 is loaded and its final classification layer is replaced with a layer suitable for CIFAR-10.

```text
Pretrained ResNet18
        │
        ▼
Feature Extraction
        │
        ▼
Original Classifier
        │
        X
        │
        ▼
10-Class Classifier
        │
        ▼
CIFAR-10 Prediction
```

The final model predicts one of the following 10 classes:

```text
airplane
automobile
bird
cat
deer
dog
frog
horse
ship
truck
```

---

# 🗂️ Dataset

The project uses the **CIFAR-10 dataset**.

CIFAR-10 contains:

* 60,000 RGB images
* 10 classes
* 50,000 training images
* 10,000 test images
* Original image size: `32 × 32`

For ResNet18, images are resized to:

```text
224 × 224
```

---

# 🔄 Data Pipeline

Training images go through augmentation and preprocessing:

```text
CIFAR-10
   │
   ▼
Training / Validation Split
   │
   ▼
Random Horizontal Flip
   │
   ▼
Random Rotation
   │
   ▼
Resize → 224 × 224
   │
   ▼
Convert to Tensor
   │
   ▼
Normalize
   │
   ▼
DataLoader
```

Validation and test images don't receive random augmentation.

They only go through deterministic preprocessing.

---

# 🏗️ Project Architecture

```text
computer-vision-api/
│
├── data/
│   └── .gitkeep
│
├── model/
│   └── best_model.pth
│
├── data_pipeline.py
├── model.py
├── train.py
├── predict.py
├── api.py
│
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

### File Responsibilities

| File               | Responsibility                                   |
| ------------------ | ------------------------------------------------ |
| `data_pipeline.py` | Dataset loading, transformations and DataLoaders |
| `model.py`         | ResNet18 model creation                          |
| `train.py`         | Training, validation and model saving            |
| `predict.py`       | Model loading and image inference                |
| `api.py`           | FastAPI application and prediction endpoint      |
| `Dockerfile`       | Container configuration                          |
| `requirements.txt` | Python dependencies                              |

---

# ⚙️ Training Pipeline

The training process follows:

```text
CIFAR-10
   ↓
Data Preparation
   ↓
Data Augmentation
   ↓
ResNet18
   ↓
Forward Pass
   ↓
Cross Entropy Loss
   ↓
Backpropagation
   ↓
Adam Optimizer
   ↓
Validation
   ↓
Best Validation Accuracy
   ↓
best_model.pth
```

The model is saved only when it achieves a better validation accuracy than the previous best model.

---

# 💻 Installation

## 1. Clone the repository

```bash
git clone <your-repository-url>
cd computer-vision-api
```

## 2. Create a virtual environment

```bash
python -m venv .venv
```

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🏋️ Train the Model

Run:

```bash
python train.py
```

The CIFAR-10 dataset will be downloaded automatically.

After training, the best model will be saved as:

```text
model/best_model.pth
```

---

# 🔮 Test Prediction Locally

The prediction logic is separated from FastAPI.

This allows the model inference pipeline to be tested independently.

The inference flow is:

```text
Input Image
    ↓
Resize
    ↓
Tensor Conversion
    ↓
Normalization
    ↓
ResNet18
    ↓
Softmax
    ↓
Predicted Class
    ↓
Confidence
```

---

# 🌐 FastAPI

Start the API:

```bash
uvicorn api:app --reload
```

The API will run at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

# 🔌 API Endpoints

## Health Check

### `GET /health`

Used to verify that the API is running.

Response:

```json
{
  "status": "healthy"
}
```

---

## Image Prediction

### `POST /predict`

Upload an image and receive the predicted CIFAR-10 class.

Example response:

```json
{
  "class": "dog",
  "confidence": 0.91
}
```

The endpoint accepts an image file and performs the complete preprocessing and inference pipeline internally.

---

# 🐳 Docker

The application can also run inside a Docker container.

## Build the image

```bash
docker build -t computer-vision-api .
```

## Run the container

```bash
docker run -p 8000:8000 computer-vision-api
```

The API is then available at:

```text
http://localhost:8000
```

Swagger documentation:

```text
http://localhost:8000/docs
```

---

# 🧪 API Workflow

Once the container/API is running:

```text
Client
  │
  │ Upload Image
  ▼
FastAPI /predict
  │
  ▼
Image Preprocessing
  │
  ▼
ResNet18
  │
  ▼
Class Probabilities
  │
  ▼
Highest Probability
  │
  ▼
JSON Response
```

---

# 🛠️ Tech Stack

### Machine Learning

* Python
* PyTorch
* Torchvision
* ResNet18
* Transfer Learning

### Computer Vision

* CIFAR-10
* Pillow
* Image preprocessing
* Data augmentation

### API

* FastAPI
* Uvicorn
* REST API
* Swagger/OpenAPI

### Deployment Packaging

* Docker

---

# 📌 Key Features

* ✅ Transfer learning with pretrained ResNet18
* ✅ CIFAR-10 image classification
* ✅ Training and validation pipeline
* ✅ Data augmentation
* ✅ Image normalization
* ✅ Best-model checkpointing
* ✅ Separate inference pipeline
* ✅ FastAPI prediction API
* ✅ Health-check endpoint
* ✅ Interactive Swagger documentation
* ✅ Dockerized application

---

# 📈 Future Improvements

Possible extensions include:

* Add a web interface for image upload
* Add prediction history
* Add more computer vision datasets
* Improve model accuracy through fine-tuning
* Add GPU-based inference
* Add automated testing
* Deploy the Docker container to a cloud platform

---

# 👨‍💻 Author

**Aditya Dhanaji Deshmukh**

Computer Vision / Machine Learning Project

---

## ⭐ Project Summary

This project demonstrates how a trained Computer Vision model can move beyond a notebook and become a usable application:

```text
Dataset
   ↓
Preprocessing
   ↓
Transfer Learning
   ↓
ResNet18 Training
   ↓
Model Checkpoint
   ↓
Inference Pipeline
   ↓
FastAPI
   ↓
Docker
```


