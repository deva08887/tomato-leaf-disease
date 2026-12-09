import os
import gdown
import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

model_path = 'plant_disease_model.h5'
if not os.path.exists(model_path):
    gdown.download(id='1uy2tjLIQCS0eKjaTatvwW0h8UnlCqwtg', output=model_path, quiet=False)

model = load_model(model_path)

class_names = [
    'Bacterial spot',
    'Early blight',
    'Late blight',
    'Leaf Mold',
    'Septoria leaf spot',
    'Spider mites Two-spotted spider mite',
    'Target Spot',
    'Tomato Yellow Leaf Curl Virus',
    'Tomato mosaic virus',
    'Healthy'
]

def predict_leaf_disease(img):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = model.predict(img_array, verbose=0)[0]
    return {class_names[i]: float(pred[i]) for i in range(len(class_names))}

interface = gr.Interface(
    fn=predict_leaf_disease,
    inputs=gr.Image(type="pil", label="Upload Tomato Leaf Image"),
    outputs=gr.Label(num_top_classes=3, label="Detected Disease & Confidence"),
    title="Tomato Leaf Disease Detection System (InceptionV3)",
    description="Upload a clear photo of a tomato leaf to identify the disease instantly."
)

interface.launch(server_name="0.0.0.0", server_port=10000)
