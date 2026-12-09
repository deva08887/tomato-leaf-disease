import os
import gdown
import gradio as gr
import numpy as np
from tflite_runtime.interpreter import Interpreter

model_path = 'plant_disease_model.tflite'
if not os.path.exists(model_path):
    gdown.download(id='1o-rLv2mW7Wa4JNPvO_kAdavz-HXAKo4j', output=model_path, quiet=False)

interpreter = Interpreter(model_path=model_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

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
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]['index'])[0]
    return {class_names[i]: float(pred[i]) for i in range(len(class_names))}

interface = gr.Interface(
    fn=predict_leaf_disease,
    inputs=gr.Image(type="pil", label="Upload Tomato Leaf Image"),
    outputs=gr.Label(num_top_classes=3, label="Detected Disease & Confidence"),
    title="Tomato Leaf Disease Detection System (InceptionV3)",
    description="Upload a clear photo of a tomato leaf to identify the disease instantly."
)

interface.launch(server_name="0.0.0.0", server_port=10000)

