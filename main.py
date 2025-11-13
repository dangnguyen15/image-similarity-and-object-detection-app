import tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageTk
import numpy as np
import cv2
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.models import Model
from sklearn.metrics.pairwise import cosine_similarity

# Color constants
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GRAY = (200, 200, 200)
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)
YELLOW = (255, 255, 0)
ORANGE = (255, 165, 0)
BLUE = (0, 0, 255)

# VGG16 model initialization
base_model = VGG16(weights='imagenet')
model = Model(inputs=base_model.input, outputs=base_model.get_layer('fc1').output)

def load_image(img_path):
    try:
        img = Image.open(img_path)
        img = img.convert('RGB')  
        img = img.resize((224, 224))  
        img = np.array(img)
        height, width, channels = img.shape
        return img, height, width, channels
    except Exception as e:
        print(f"Error loading image from {img_path}: {e}")
        return None, None, None, None

def extract_features(img):
    img = keras_image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    features = model.predict(img)
    return features.flatten()

def calculate_cosine_similarity(features1, features2):
    similarity = cosine_similarity([features1], [features2])
    return similarity[0][0]

def detect_objects(img):
    net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
    classes = []
    with open("coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]

    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

    blob = cv2.dnn.blobFromImage(img, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    height, width, _ = img.shape
    objects = []
    class_ids = []
    confidences = []
    boxes = []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    for i in range(len(boxes)):
        if i in indexes:
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img, label, (x, y + 30), cv2.FONT_HERSHEY_PLAIN, 3, (0, 255, 0), 3)
            objects.append(label)

    return img, objects

def open_image(label, image_var):
    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
    if file_path:
        img, height, width, _ = load_image(file_path)
        if img is not None:
            img_display = Image.fromarray(img)
            img_display = img_display.resize((400, 400))
            photo = ImageTk.PhotoImage(img_display)
            label.config(image=photo)
            label.image = photo
            image_var.set(file_path)
            if image1_path.get() and image2_path.get():
                btn_calculate_similarity.config(state=tk.NORMAL)
        else:
            label.config(image=None)
            label.image = None
            image_var.set("")
            btn_calculate_similarity.config(state=tk.DISABLED)
            print(f"Failed to load image from {file_path}")

def calculate_similarity():
    image1_path_val = image1_path.get()
    image2_path_val = image2_path.get()

    img1, _, _, _ = load_image(image1_path_val)
    img2, _, _, _ = load_image(image2_path_val)

    if img1 is None or img2 is None:
        return

    features1 = extract_features(img1)
    features2 = extract_features(img2)
    similarity = calculate_cosine_similarity(features1, features2)
    similarity_label.config(text=f"Cosine similarity: {similarity:.2f} / 1.00")

    # Detect objects in both images
    img1_with_objects, objects1 = detect_objects(img1.copy())
    img2_with_objects, objects2 = detect_objects(img2.copy())

    # Display images with detected objects
    display_image(img1_with_objects, label_image1)
    display_image(img2_with_objects, label_image2)

    # Objects
    objects1_label.config(text=f"Objects in Image 1: {', '.join(objects1)}")
    objects2_label.config(text=f"Objects in Image 2: {', '.join(objects2)}")

def display_image(img, label):
    img_display = Image.fromarray(img)
    img_display = img_display.resize((400, 400))
    photo = ImageTk.PhotoImage(img_display)
    label.config(image=photo)
    label.image = photo

# Create the main tkinter window
root = tk.Tk()
root.title("IMAGE SIMILARITY/OBJECT DETECTION")

# Initialize StringVar for storing image paths
image1_path = tk.StringVar()
image2_path = tk.StringVar()

# Define style for the blue button
style = ttk.Style()
style.configure('blue.TButton', foreground='black', background='blue')

# Define style for the red button
style.configure('red.TButton', foreground='black', background='red')

# Create frames for organizing widgets
frame1 = tk.Frame(root, padx=10, pady=10)
frame1.grid(row=0, column=0, padx=10, pady=10)

frame2 = tk.Frame(root, padx=10, pady=10)
frame2.grid(row=0, column=1, padx=10, pady=10)

# Labels for displaying images
label_image1 = tk.Label(frame1)
label_image1.pack()

label_image2 = tk.Label(frame2)
label_image2.pack()

# Button to load Image 1
btn_load_image1 = ttk.Button(frame1, text="Upload Image 1", style='blue.TButton', command=lambda: open_image(label_image1, image1_path))
btn_load_image1.pack(pady=10)

# Button to load Image 2
btn_load_image2 = ttk.Button(frame2, text="Upload Image 2", style='blue.TButton', command=lambda: open_image(label_image2, image2_path))
btn_load_image2.pack(pady=10)

# Button to calculate similarity
btn_calculate_similarity = ttk.Button(root, text="Calculate Similarity", style='red.TButton', state=tk.DISABLED, command=calculate_similarity)
btn_calculate_similarity.grid(row=1, columnspan=2, pady=10)

# Label to display similarity
similarity_label = ttk.Label(root, text="")
similarity_label.grid(row=2, columnspan=2)

# Labels to display detected objects
objects1_label = ttk.Label(root, text="")
objects1_label.grid(row=3, column=0, padx=10, sticky=tk.W)

objects2_label = ttk.Label(root, text="")
objects2_label.grid(row=3, column=1, padx=10, sticky=tk.W)

# Start the tkinter main loop
root.mainloop()
