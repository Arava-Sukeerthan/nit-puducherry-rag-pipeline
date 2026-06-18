import os
import pickle
import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# =========================
# LOAD CLIP MODEL
# =========================
print("\nLoading CLIP Model...\n")

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

print("CLIP Loaded")

# =========================
# IMAGE FOLDER
# =========================
IMAGE_FOLDER = "src/outputs/extracted_images"

# =========================
# STORE EMBEDDINGS
# =========================
image_embeddings = []
image_paths = []

# =========================
# PROCESS IMAGES
# =========================
for image_file in os.listdir(IMAGE_FOLDER):
    try:
        image_path = os.path.join(IMAGE_FOLDER, image_file)
        image = Image.open(image_path).convert("RGB")
        
        # --- Bulletproof Embedding Logic ---
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            # get_image_features ensures we get the projected embeddings 
            # (crucial if you plan to match these against text later!)
            outputs = model.get_image_features(**inputs)
            
        # Safety check: Unpack the wrapper object if necessary
        if hasattr(outputs, 'image_embeds'):
            tensor = outputs.image_embeds
        elif hasattr(outputs, 'pooler_output'):
            tensor = outputs.pooler_output
        elif isinstance(outputs, torch.Tensor):
            tensor = outputs # It's already a clean tensor
        else:
            tensor = outputs[0] # Fallback
            
        # NOW we can safely move the pure tensor to CPU and convert to numpy
        embedding = tensor.cpu().numpy().flatten()
        # --------------------------------------------------

        image_embeddings.append(embedding)
        image_paths.append(image_path)

        print(f"Embedded: {image_file}")

    except Exception as e:
        print(f"Error: {image_file} -> {e}")

# =========================
# CONVERT TO NUMPY
# =========================
image_embeddings = np.array(image_embeddings, dtype=np.float32)

print("\nFINAL EMBEDDING SHAPE:\n")
print(image_embeddings.shape)

# =========================
# SAVE EMBEDDINGS
# =========================
# Ensure the output directory exists before saving
os.makedirs("src/outputs", exist_ok=True)

with open("src/outputs/image_embeddings.pkl", "wb") as f:
    pickle.dump(
        {
            "embeddings": image_embeddings,
            "paths": image_paths
        },
        f
    )

print("\nIMAGE EMBEDDINGS SAVED")