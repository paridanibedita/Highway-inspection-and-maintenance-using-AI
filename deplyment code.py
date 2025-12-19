#!pip install ultralytics gradio opencv-python

from ultralytics import YOLO
import gradio as gr
import cv2


# Load your trained segmentation model
model = YOLO("/content/runs/segment/train2/weights/best.pt")

def predict(image):
    # Run prediction
    results = model.predict(source=image, save=False, conf=0.3)
    plotted_img = results[0].plot()  # Annotated image

    # Get detected labels
    names = results[0].names
    boxes = results[0].boxes
    classes = boxes.cls.cpu().numpy().astype(int)

    # Generate label summary
    summary = {}
    for cls_id in classes:
        label = names[cls_id]
        summary[label] = summary.get(label, 0) + 1

    # Create text summary
    response = "\n".join(f"{label}: {count}" for label, count in summary.items())

    return plotted_img, response

# Gradio interface
interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload Road Image"),
    outputs=[
        gr.Image(type="numpy", label="Predicted Image"),
        gr.Textbox(label="Detected Object Conditions")
    ],
    title="Highway maintenance",
    description="Upload a road image to detect barriers, pavement markers, and their conditions (good/bad)."
)

interface.launch()