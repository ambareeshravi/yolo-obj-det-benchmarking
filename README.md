run `./setup.sh` to set the environments and builds up
run `./benchmark.sh` to run the benchmarks

The output looks like
```
[+] Running Benchmarks...

==== Starting Python ONNX YOLO obj-det Benchmark ====
Warming up for 10 runs...
Measuring inference time for 100 runs...
Benchmark progress: 100/100
Benchmark complete!

--- Python ONNX Runtime (CPU) Results ---
Total time: 3.70 seconds
Average time per inference: 36.99 ms
Median time per inference: 35.98 ms
Throughput: 27.04 inferences/second
=====================================================



==== Starting C++ ONNX YOLO obj-det Benchmark ====
Loading ONNX model from: models/yolo11n.onnx
Creating synthetic input data...
Running test inference...
Test inference successful!

--- Starting Benchmark ---
Performing 10 warm-up runs...
Warm-up progress: 10/10
Warm-up complete!

Performing 100 benchmark runs...
Benchmark progress: 100/100
C++ (CPU)Benchmark complete!

--- C++ ONNX Runtime (CPU) Results ---
Total time: 2.59 seconds
Average time per inference: 25.91 ms
Median time per inference: 25.62 ms
Throughput: 38.60 inferences/second
=====================================================




==== Starting Rust ONNX YOLO obj-det Benchmark ====
Loading ONNX model from: models/yolo11n.onnx
Model loaded successfully!
Creating synthetic input data...
Input tensor shape: [1, 3, 480, 480]
Creating ONNX input value...
Running test inference...
Test inference successful!

--- Starting Benchmark ---
Performing 10 warm-up runs...
Warm-up progress: 10/10
Warm-up complete!

Performing 100 benchmark runs...
Benchmark progress: 100/100
Rust ONNX Runtime (CPU) Benchmark complete!

--- Benchmark Results ---
Total time for 100 runs: 2.50s
Average time per inference: 25.01 ms
Median time per inference: 24.97 ms
Throughput: 39.99 inferences/second
=====================================================


Benchmark execution finished successfully.
```