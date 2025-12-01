import os
import glob
import xml.etree.ElementTree as ET
import shutil
import random
from tqdm import tqdm

# Setup Path
BASE_DIR = os.getcwd() # Path folder project saat ini
RAW_DIR = os.path.join(BASE_DIR, 'dataset_raw')
OUTPUT_DIR = os.path.join(BASE_DIR, 'datasets', 'face_mask')

# Config
classes = ['with_mask', 'without_mask', 'mask_weared_incorrect']
class_map = {cls: i for i, cls in enumerate(classes)}

def convert_box(size, box):
    dw, dh = 1. / size[0], 1. / size[1]
    x, y = (box[0] + box[1]) / 2.0, (box[2] + box[3]) / 2.0
    w, h = box[1] - box[0], box[3] - box[2]
    return (x * dw, y * dh, w * dw, h * dh)

def convert_annotation(xml_file, output_path):
    if not os.path.exists(xml_file): return False
    tree = ET.parse(xml_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    with open(output_path, 'w') as out_file:
        for obj in root.iter('object'):
            cls = obj.find('name').text
            if cls not in classes: continue
            cls_id = class_map[cls]
            xmlbox = obj.find('bndbox')
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
                 float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
            bb = convert_box((w, h), b)
            out_file.write(f"{cls_id} {bb[0]} {bb[1]} {bb[2]} {bb[3]}\n")
    return True

# Main Execution
if __name__ == "__main__":
    # Bersihkan folder lama
    if os.path.exists(OUTPUT_DIR): shutil.rmtree(OUTPUT_DIR)
    
    for split in ['train', 'val']:
        os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

    # Cari gambar (Recursive)
    raw_images = glob.glob(os.path.join(RAW_DIR, '**', '*.png'), recursive=True)
    if not raw_images:
        print("❌ Error: Tidak ada gambar di folder dataset_raw!")
        exit()
        
    random.seed(42)
    random.shuffle(raw_images)
    
    split_idx = int(len(raw_images) * 0.8)
    splits = {'train': raw_images[:split_idx], 'val': raw_images[split_idx:]}

    print(f"Mulai konversi {len(raw_images)} gambar...")
    
    for split, files in splits.items():
        for img_path in tqdm(files, desc=f"Processing {split}"):
            # Logika mencari XML
            xml_path = img_path.replace('images', 'annotations').replace('.png', '.xml')
            if not os.path.exists(xml_path):
                # Fallback search
                folder_path, filename = os.path.split(img_path)
                parent_folder = os.path.dirname(folder_path) # Naik satu level
                xml_path = os.path.join(parent_folder, 'annotations', filename.replace('.png', '.xml'))

            filename = os.path.basename(img_path)
            label_name = filename.replace('.png', '.txt')
            
            if convert_annotation(xml_path, os.path.join(OUTPUT_DIR, 'labels', split, label_name)):
                shutil.copy(img_path, os.path.join(OUTPUT_DIR, 'images', split, filename))

    print("\n✅ Setup Dataset Selesai!")
    
    # Buat data.yaml otomatis
    yaml_content = f"""
path: {OUTPUT_DIR.replace(os.sep, '/')} # Absolute path (safe for Windows)
train: images/train
val: images/val

nc: 3
names: {classes}
"""
    with open('data.yaml', 'w') as f:
        f.write(yaml_content)
    print("✅ File data.yaml berhasil dibuat.")