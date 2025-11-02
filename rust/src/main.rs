use ort::{
    session::Session,
    session::builder::GraphOptimizationLevel, 
    value::Value,
    execution_providers::CPUExecutionProvider,
};
use ndarray::{Array, ArrayD, IxDyn};
use rand::Rng;
use std::time::Instant;
use clap::Parser;

// --- Configuration ---
/// A simple ONNX Runtime benchmark tool using the ORT Rust bindings.
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Path to the ONNX model file (e.g., models/yolo11n.onnx)
    #[arg(long, default_value = "models/yolo11n.onnx")]
    onnx_model_path: String,

    /// Batch size for inference
    #[arg(long, default_value_t = 1)]
    batch_size: usize,

    /// Input size (assumes square input, e.g., 480 for 480x480)
    #[arg(long, default_value_t = 480)]
    input_size: usize,

    /// Number of warm-up runs
    #[arg(long, default_value_t = 10)]
    num_warmup: usize,

    /// Number of benchmark runs
    #[arg(long, default_value_t = 100)]
    num_runs: usize,
}

fn run_rust_benchmark(args: Args) -> ort::Result<()> {
    // 1. Initialize ONNX Runtime Environment
    println!("\n\n==== Starting Rust ONNX YOLO obj-det Benchmark ====");
    
    // Note: It's good practice to set up the environment before creating sessions
    let init_builder = ort::init()
        .with_name("YoloV11_CPU_Benchmark")
        .with_execution_providers([
            // Ensure we include the CPUExecutionProvider
            CPUExecutionProvider::default().build()
        ]);
    
    // The environment is created globally when commit() is called.
    init_builder.commit()?;

    // 2. Create the Session and load model
    println!("Loading ONNX model from: {}", args.onnx_model_path);
    
    // Using a block to ensure the Session is dropped correctly if an error occurs
    let mut session = Session::builder()?
        // Optimization level 3 is often recommended for performance
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        // Set number of threads for intra-op parallelism
        .with_intra_threads(4)?
        .commit_from_file(&args.onnx_model_path)?;

    println!("Model loaded successfully!");

    // 3. Prepare synthetic input data (f32, Bx3xHxW)
    println!("Creating synthetic input data...");
    let input_shape = [
        args.batch_size, 
        3, 
        args.input_size, 
        args.input_size
    ];
    let mut rng = rand::thread_rng();
    
    // Create an ArrayD (Dynamic-dimension array) of f32, filled with random data
    let input_data: ArrayD<f32> = Array::from_shape_fn(
        IxDyn(&input_shape),
        |_| rng.r#gen::<f32>(),
    );

    println!("Input tensor shape: {:?}", input_shape);

    // 4. Create ONNX Value from input tensor
    println!("Creating ONNX input value...");
    let input_value = Value::from_array(input_data)?;
    
    // 5. Perform a single test inference
    println!("Running test inference...");
    // Use the model's expected input name, "images" in this case
    session.run(ort::inputs!["images" => &input_value])?;
    println!("Test inference successful!");

    // After successful test inference, add benchmarking
    println!("\n--- Starting Benchmark ---");
    
    // Warm-up runs
    println!("Performing {} warm-up runs...", args.num_warmup);
    for i in 0..args.num_warmup {
        session.run(ort::inputs!["images" => &input_value])?;
        print!("\rWarm-up progress: {}/{}", i + 1, args.num_warmup);
    }
    println!("\nWarm-up complete!");

    // Benchmark runs
    println!("\nPerforming {} benchmark runs...", args.num_runs);
    let mut total_duration = std::time::Duration::new(0, 0);
    let mut durations = Vec::with_capacity(args.num_runs);

    for i in 0..args.num_runs {
        let start = Instant::now();
        session.run(ort::inputs!["images" => &input_value])?;
        let duration = start.elapsed();
        
        total_duration += duration;
        durations.push(duration);
        
        print!("\rBenchmark progress: {}/{}", i + 1, args.num_runs);
    }
    println!("\nRust ONNX Runtime (CPU) Benchmark complete!");

    // Calculate statistics
    let avg_duration = total_duration.as_secs_f64() / args.num_runs as f64;
    // Sort to find the median
    durations.sort();
    let median_duration = durations[args.num_runs / 2].as_secs_f64();
    
    // Print results
    println!("\n--- Benchmark Results ---");
    println!("Total time for {} runs: {:.2?}", args.num_runs, total_duration);
    println!("Average time per inference: {:.2?} ms", avg_duration * 1000.0);
    println!("Median time per inference: {:.2?} ms", median_duration * 1000.0);
    println!("Throughput: {:.2} inferences/second", 1.0 / avg_duration);
    println!("=====================================================\n\n");

    Ok(())
}

fn main() {
    // The previous custom macOS panic handler has been removed.
    // This allows the default system handlers to manage C++ library teardown, 
    // which should resolve the "mutex lock failed" exception.

    // Call Args::parse() once. This function handles parsing from environment args by default.
    let args = Args::parse();

    match run_rust_benchmark(args) {
        Ok(_) => println!("Benchmark execution finished successfully."),
        Err(e) => eprintln!("An error occurred during benchmark execution: {}", e),
    }
}
