echo "\n\n[+] Running Benchmarks...\n"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate yolo-benchmark
python3 ./python/python_benchmark.py
./cpp/build/cpp_benchmark
./rust/target/release/rust-obj-det