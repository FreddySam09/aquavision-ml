# Install necessary libraries (if not already installed)
# !pip install ultralytics

# Import required libraries
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
import cv2
import numpy as np

# Add safe globals to allow loading of DetectionModel
torch.serialization.add_safe_globals([DetectionModel])

# Define IoU function to compute overlap between two bounding boxes
def box_iou(box1, box2):
    # box1 and box2 are [x1, y1, x2, y2]
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

# Function to draw text with background
def draw_text_with_bg(img, text, org, font, font_scale, thickness, text_color, bg_color, padding=2):
    x, y = org
    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x -= padding
    y -= text_h + padding
    cv2.rectangle(img, (int(x), int(y)), (int(x + text_w + 2 * padding), int(y + text_h + 2 * padding)), bg_color, -1)
    cv2.putText(img, text, org, font, font_scale, text_color, thickness)

# Load the YOLOv8 models
waste_model = YOLO('ocean-waste-model.pt')  # Replace with your waste model path
marine_life_model = YOLO('marine-life-model.pt')  # Replace with your marine life model path

# Define class names for both models
waste_names = ['pbag', 'can', 'cellphone', 'electronics', 'gbottle', 'glove', 'metal', 'misc', 'net', 'Mask', 'pbottle', 'plastic', 'rod', 'sunglasses', 'tire']
marine_names = ['eel', 'fish', 'jellyfish', 'lionfish', 'lobster']

# Function to process an image with both models
def process_image(image_path, waste_model, marine_life_model, waste_names, marine_names, iou_threshold=0.5):
    # Load the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")

    # Run inference with both models with confidence thresholds
    results_waste = waste_model(image_path, conf=0.5)
    results_marine = marine_life_model(image_path, conf=0.4)

    # Extract detections from both models
    boxes_waste = results_waste[0].boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
    scores_waste = results_waste[0].boxes.conf.cpu().numpy()
    labels_waste = results_waste[0].boxes.cls.cpu().numpy().astype(int)

    boxes_marine = results_marine[0].boxes.xyxy.cpu().numpy()
    scores_marine = results_marine[0].boxes.conf.cpu().numpy()
    labels_marine = results_marine[0].boxes.cls.cpu().numpy().astype(int)

    # Step 1: Draw all marine life detections (teal-like green boxes)
    for i, box in enumerate(boxes_marine):
        x1, y1, x2, y2 = map(int, box)
        label = marine_names[int(labels_marine[i])]
        score = scores_marine[i]
        text = f"{label} {score:.2f}"
        box_color = (141, 242, 58)  # Softer teal-like green
        cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2)  # Slightly thicker teal box
        draw_text_with_bg(img, text, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1, (0, 0, 0), box_color)  # Black text, teal background

    # Step 2: For each waste detection, check for overlaps with marine life detections
    for i, box_w in enumerate(boxes_waste):
        # Compute IoU with all marine life boxes
        ious = [box_iou(box_w, box_m) for box_m in boxes_marine]
        max_iou = max(ious) if ious else 0

        # If max IoU is less than the threshold, draw the waste detection (maroon-like red box)
        if max_iou < iou_threshold:
            x1, y1, x2, y2 = map(int, box_w)
            label = waste_names[int(labels_waste[i])]
            score = scores_waste[i]
            text = f"{label} {score:.2f}"
            box_color = (81, 81, 237)  # Muted maroon-like red
            cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 2)  # Slightly thicker maroon box
            draw_text_with_bg(img, text, (x1, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1, (0, 0, 0), box_color)  # Black text, maroon background

    # Save the output image
    output_path = 'output.jpg'
    cv2.imwrite(output_path, img)
    print(f"Output image saved as {output_path}")

# Example usage
image_path = 'test_images/plasticbag-fishes-3.jpg'  # Replace with your image path
process_image(image_path, waste_model, marine_life_model, waste_names, marine_names)

#d:\myApps\combined-ocean-ml\pi-4-ml.zip