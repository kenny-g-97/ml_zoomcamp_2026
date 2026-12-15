import os

import numpy as np
import onnxruntime as ort
from keras_image_helper import create_preprocessor

import pickle
from typing import Literal
from pydantic import BaseModel, Field

from fastapi import FastAPI
import uvicorn




model_name = os.getenv('MODEL_PATH', 'clothing-model.onnx')

#onnx_model_path = "clothing_classifier_mobilenet_v2_latest.onnx"
session = ort.InferenceSession(model_name, providers=["CPUExecutionProvider"])

inputs = session.get_inputs()
outputs = session.get_outputs()

input_name = inputs[0].name
output_name = outputs[0].name


def preprocess_pytorch_style(X):
    # X: shape (1, 299, 299, 3), dtype=float32, values in [0, 255]
    X = X / 255.0

    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)

    # Convert NHWC → NCHW
    # from (batch, height, width, channels) → (batch, channels, height, width)
    X = X.transpose(0, 3, 1, 2)  

    # Normalize
    X = (X - mean) / std

    return X.astype(np.float32)


preprocessor = create_preprocessor(preprocess_pytorch_style, target_size=(224, 224))

classes = [
    'dress',
    'hat',
    'longsleeve',
    'outwear',
    'pants',
    'shirt',
    'shoes',
    'shorts',
    'skirt',
    't-shirt'
]


def predict_single(url):
    X = preprocessor.from_url(url)
    session_run = session.run([output_name], {input_name: X})
    predictions = session_run[0][0].tolist()
    return dict(zip(classes, predictions))



def lambda_handler(event, context):    
    url = event['url']
    result = predict(url)
    return result


class PredictResponse(BaseModel):
    predictions: dict[str, float]
    top_class: str
    top_probability: float


class Request(BaseModel):
    url: str = Field(..., example="http://bit.ly/mlbookcamp-pants")



app = FastAPI(title="clothing-model")

@app.post("/predict")
def predict(request: Request) -> PredictResponse:
    predictions = predict_single(request.url)

    top_class = max(predictions, key=predictions.get)
    top_probability = predictions[top_class]

    return PredictResponse(
        predictions=predictions, 
        top_class=top_class,
        top_probability=top_probability
    )



@app.get("/health")
def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)