import os
from ultralytics import YOLO

# Sesuaikan path ini dengan lokasi file best.pt di screenshot kamu
# Biasanya ada di dalam folder runs/detect/...
model_path = os.path.join('mask_project_local', 'run_12', 'weights', 'best.pt')

# Cek apakah file ada
if not os.path.exists(model_path):
    print(f"❌ File tidak ditemukan di: {model_path}")
    print("Cek lagi folder runs/detect/ kamu, cari folder run terakhir.")
else:
    print(f"✅ Memuat model dari: {model_path}")
    model = YOLO(model_path)
    
    # Jalankan webcam
    # conf=0.5 artinya hanya tampilkan kotak jika yakin > 50%
    # Kamu bisa turunkan ke 0.3 kalau modelnya malu-malu mendeteksi
    model.predict(source=0, show=True, conf=0.5)