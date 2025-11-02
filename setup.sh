cd python/

echo "\n[+] Setting up Python env..."
./setup-python.sh
cd ..

echo "Activating conda environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate yolo-benchmark

echo "\n[+] Downloading YOLOv11n model and exporting..."
mkdir -p models/
yolo export model=models/yolo11n.pt format=onnx imgsz=480,480

echo "\n[+] Setting up Rust env..."
cd rust/
rm -rf target/
cargo build --release
cd ..

echo "\n[+] Setting up C++ env..."
cd cpp/
rm -rf build/
./build-cpp.sh

