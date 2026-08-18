from io import BytesIO

from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image

from predict import predict_image


app = FastAPI(
    title="CIFAR-10 Computer Vision API",
    description="Image classification API using ResNet18",
    version="1.0.0"
)


@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image."
        )

    try:

        contents = await file.read()

        image = Image.open(
            BytesIO(contents)
        ).convert("RGB")

        result = predict_image(image)

        return result

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )