from PIL import Image
import numpy as np
import face_recognition

# CHANGE THIS PATH if needed
IMAGE_PATH = "training_images/madhuri/1.jpg"

try:
    # 1. Open image using PIL (strongest loader)
    img_pil = Image.open(IMAGE_PATH)

    # 2. FORCE RGB (IMPORTANT)
    img_pil = img_pil.convert("RGB")

    # 3. Convert to numpy uint8 array
    img = np.array(img_pil, dtype=np.uint8)

    print("Image shape:", img.shape)
    print("Image dtype:", img.dtype)

    # 4. Detect faces
    faces = face_recognition.face_locations(img, model="hog")

    print("Faces found:", len(faces))

except Exception as e:
    print("ERROR:", e)
