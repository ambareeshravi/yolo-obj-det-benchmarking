import argparse
import time
import numpy as np
import onnxruntime as ort

def run_python_benchmark(args):
    print("==== Starting Python ONNX YOLO obj-det Benchmark ====")
    args.dtype = np.dtype(args.dtype)
    # 1. Load the ONNX model and create a session
    # We explicitly specify CPUExecutionProvider for a clear comparison
    # ort.SessionOptions() can be used for thread control, but defaults are often good.
    try:
        session = ort.InferenceSession(
            args.model, 
            providers=['CPUExecutionProvider']
        )
    except Exception as e:
        print(f"Error loading ONNX model in Python: {e}")
        print("Please check the model path and ensure 'onnxruntime' is installed.")
        return

    # 2. Prepare synthetic input data
    input_name = session.get_inputs()[0].name
    input_shape = (args.batch_size, 3, args.input_size, args.input_size)
    # The data must be in the correct format (e.g., normalized, preprocessed)
    input_data = np.random.rand(*input_shape).astype(args.dtype) 

    # 3. Warm-up runs
    print(f"Warming up for {args.num_warmup} runs...")
    for _ in range(args.num_warmup):
        _ = session.run(None, {input_name: input_data})

    # 4. Measure inference time
    print(f"Measuring inference time for {args.num_runs} runs...")
    durations = []  # Store individual run durations
    total_time = 0
    
    for i in range(args.num_runs):
        start = time.time()
        _ = session.run(None, {input_name: input_data})
        duration = time.time() - start
        
        total_time += duration
        durations.append(duration)
        
        # Show progress
        print(f"\rBenchmark progress: {i + 1}/{args.num_runs}", end="")
    print("\nBenchmark complete!")

    # 5. Calculate and print results
    avg_duration = total_time / args.num_runs
    avg_inference_time_ms = avg_duration * 1000

    # Calculate median duration
    durations.sort()
    median_duration = durations[args.num_runs // 2]
    median_inference_time_ms = median_duration * 1000

    # Calculate throughput
    throughput = 1.0 / avg_duration

    print("\n--- Python ONNX Runtime (CPU) Results ---")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Average time per inference: {avg_inference_time_ms:.2f} ms")
    print(f"Median time per inference: {median_inference_time_ms:.2f} ms")
    print(f"Throughput: {throughput:.2f} inferences/second")
    print("=====================================================\n\n")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv11 ONNX Runtime Python Benchmark")
    parser.add_argument("--model", type=str, default="models/yolo11n.onnx", help="Path to the ONNX model file")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for inference")
    parser.add_argument("--input-size", type=int, default=480, help="Input image size (assumed square)")
    parser.add_argument("--num-warmup", type=int, default=10, help="Number of warm-up runs")
    parser.add_argument("--num-runs", type=int, default=100, help="Number of measured runs")
    parser.add_argument("--dtype", type=str, default="float32", help="Data type for input (e.g., float32)")
    args = parser.parse_args()
    run_python_benchmark(args)