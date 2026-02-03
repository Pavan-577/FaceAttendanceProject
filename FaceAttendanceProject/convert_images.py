from PIL import Image
import os

BASE_DIR = "training_images"

for person in os.listdir(BASE_DIR):
    person_path = os.path.join(BASE_DIR, person)
    if not os.path.isdir(person_path):
        continue

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        try:
            img = Image.open(img_path)
            img = img.convert("RGB")   # FORCE RGB
            new_name = os.path.splitext(img_name)[0] + ".jpg"
            new_path = os.path.join(person_path, new_name)
            img.save(new_path, "JPEG")

            if img_path != new_path:
                os.remove(img_path)

            print(f"[OK] Converted {new_path}")

        except Exception as e:
            print(f"[SKIP] {img_path}")
