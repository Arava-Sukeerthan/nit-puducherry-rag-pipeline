import fitz
import os

# =========================
# CONFIG
# =========================

PDF_FOLDER = "data"
OUTPUT_FOLDER = "src/outputs/extracted_images"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =========================
# EXTRACT IMAGES
# =========================

for pdf_file in os.listdir(PDF_FOLDER):

    if pdf_file.endswith(".pdf"):

        pdf_path = os.path.join(PDF_FOLDER, pdf_file)

        print(f"\nProcessing: {pdf_file}")

        doc = fitz.open(pdf_path)

        for page_index in range(len(doc)):

            page = doc[page_index]

            images = page.get_images(full=True)

            for img_index, img in enumerate(images):

                xref = img[0]

                base_image = doc.extract_image(xref)

                image_bytes = base_image["image"]

                image_ext = base_image["ext"]

                image_name = (

                    f"{pdf_file}_page"

                    f"_{page_index+1}_{img_index}.{image_ext}"

                )

                image_path = os.path.join(

                    OUTPUT_FOLDER,
                    image_name

                )

                with open(image_path, "wb") as f:

                    f.write(image_bytes)

        print(f"Completed: {pdf_file}")

print("\nALL IMAGES EXTRACTED")