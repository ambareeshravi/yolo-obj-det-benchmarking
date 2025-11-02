echo "Setting up Python environment for YOLO benchmarking with ONNX..."

if ! conda env list | grep -q '^yolo-benchmark\s'; then
    source $(conda info --base)/etc/profile.d/conda.sh
    conda create -n yolo-benchmark python=3.10 -y
    conda activate yolo-benchmark
    pip install numpy onnx onnxruntime torch ultralytics
    conda deactivate
else
    echo "Conda environment 'yolo-benchmark' already exists. Skipping creation."
fi

echo "Run 'conda activate yolo-benchmark' to use the Python environment."