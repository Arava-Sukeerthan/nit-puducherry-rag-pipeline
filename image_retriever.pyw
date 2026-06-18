import os
import pickle
import numpy as np
import torch
import open_clip
from transformers import CLIPProcessor, CLIPModel

# =========================
# LOAD CLIP MODEL
# =========================
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# =========================
# LOAD IMAGE EMBEDDINGS
# =========================
EMBEDDING_FILE = "src/outputs/image_embeddings.pkl"

with open(EMBEDDING_FILE, "rb") as f:
    data = pickle.load(f)

image_embeddings = np.array(data["embeddings"], dtype=np.float32)

# =========================
# REBUILD IMAGE PATHS
# =========================
image_paths = []

for original_path in data["paths"]:

    filename = os.path.basename(

        original_path.replace("\\", "/")

    )

    corrected_path = os.path.join(

        "src",
        "outputs",
        "extracted_images",
        filename

    )

    image_paths.append(

        corrected_path

    )
print("\nSample Image Paths:\n")

for p in image_paths[:5]:

    print(p)

print(f"\nLoaded {len(image_paths)} image paths")

# =========================
# NORMALIZE IMAGE EMBEDDINGS
# =========================
image_embeddings = (
    image_embeddings / np.linalg.norm(image_embeddings, axis=1, keepdims=True)
)

# =========================
# CONTEXT FILTER
# =========================
def filter_images_by_context(retrieved_chunks, image_paths):
    relevant_indices = set()
    for chunk in retrieved_chunks:
        metadata = chunk.metadata
        source_file = metadata.get("source_file", "")
        source_name = os.path.basename(source_file).replace(".pdf", "").lower()

        for idx, image_path in enumerate(image_paths):
            image_name = os.path.basename(image_path).lower()
            if source_name in image_name:
                relevant_indices.add(idx)

    return list(relevant_indices)

# =========================
# RETRIEVE IMAGES
# =========================
def retrieve_medical_images(query, retrieved_chunks=None, top_k=5):
    # QUERY EMBEDDING
    inputs = processor(
        text=[query],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    with torch.no_grad():
        # Generate the text features
        outputs = model.get_text_features(**inputs)
        
    # --- Bulletproof Unpacking for Text ---
    if hasattr(outputs, 'text_embeds'):
        tensor = outputs.text_embeds
    elif hasattr(outputs, 'pooler_output'):
        tensor = outputs.pooler_output
    elif isinstance(outputs, torch.Tensor):
        tensor = outputs # It's already a clean tensor
    else:
        tensor = outputs[0] # Fallback
        
    # NOW safely move to CPU and convert to numpy
    query_embedding = tensor.cpu().numpy().flatten()
    # --------------------------------------
    
    # NORMALIZE QUERY
    query_embedding = query_embedding / np.linalg.norm(query_embedding)

    # CONTEXT FILTER
    if retrieved_chunks:
        filtered_indices = filter_images_by_context(retrieved_chunks, image_paths)
        # Fallback if filter eliminates everything
        if not filtered_indices:
            filtered_indices = list(range(len(image_paths)))
    else:
        filtered_indices = list(range(len(image_paths)))

    filtered_embeddings = image_embeddings[filtered_indices]

    # COSINE SIMILARITY
    similarities = np.dot(filtered_embeddings, query_embedding)
    sorted_indices = np.argsort(similarities)[::-1]
    
    results = []
    
    for idx in sorted_indices[:top_k]:
        real_idx = filtered_indices[idx]
        image_path = image_paths[real_idx]
        
        if os.path.exists(image_path):
            results.append(
                (
                    image_path,
                    float(similarities[idx])
                )
            )

            
    return results

# =========================
# TEST
# =========================
if __name__ == "__main__":
    test_query = input("\nEnter Query: ")
    test_results = retrieve_medical_images(test_query)
    
    print("\nFinal Retrieved Output:\n")
    if test_results:
        for path, score in test_results:
            print(f"{path} (Score: {score:.4f})")
    else:
        print("No images found or paths do not exist.")