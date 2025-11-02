use ort::{
    session::Session,
    session::builder::GraphOptimizationLevel, 
    session::builder::SessionBuilder, 
    value::Value,
    execution_providers::CPUExecutionProvider,  // Add this import
};
use ndarray::{Array, ArrayD, IxDyn};
use rand::Rng;
use std::{time::Instant, path::Path}; // Added back Instant

// --- Configuration ---
const ONNX_MODEL_PATH: &str = "models/yolo11n.onnx";
const BATCH_SIZE: usize = 1;
const INPUT_SIZE: usize = 480;
const NUM_WARMUP: usize = 10; 
const NUM_RUNS: usize = 100;

fn run_rust_benchmark() -> ort::Result<()> {
    // 1. Initialize ONNX Runtime Environment
    println!("Initializing ONNX Runtime...");
    
    let init_builder = ort::init()
        .with_name("YoloV11_CPU_Benchmark")
        .with_execution_providers([
            CPUExecutionProvider::default().build()
        ]);
    
    init_builder.commit()?;

    // 2. Create the Session and load model
    println!("Loading ONNX model from: {}", ONNX_MODEL_PATH);
    
    let mut session = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(4)?
        .commit_from_file(ONNX_MODEL_PATH)?;

    println!("Model loaded successfully!");

    // 3. Prepare synthetic input data (f32, 1x3x480x480)
    println!("Creating synthetic input data...");
    let input_shape = [BATCH_SIZE, 3, INPUT_SIZE, INPUT_SIZE];
    let mut rng = rand::thread_rng();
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
    session.run(ort::inputs!["images" => &input_value])?;
    println!("Test inference successful!");

    // After successful test inference, add benchmarking
    println!("\n--- Starting Benchmark ---");
    
    // Warm-up runs
    println!("Performing {} warm-up runs...", NUM_WARMUP);
    for i in 0..NUM_WARMUP {
        session.run(ort::inputs!["images" => &input_value])?;
        print!("\rWarm-up progress: {}/{}", i + 1, NUM_WARMUP);
    }
    println!("\nWarm-up complete!");

    // Benchmark runs
    println!("\nPerforming {} benchmark runs...", NUM_RUNS);
    let mut total_duration = std::time::Duration::new(0, 0);
    let mut durations = Vec::with_capacity(NUM_RUNS);

    for i in 0..NUM_RUNS {
        let start = Instant::now();
        session.run(ort::inputs!["images" => &input_value])?;
        let duration = start.elapsed();
        
        total_duration += duration;
        durations.push(duration);
        
        print!("\rBenchmark progress: {}/{}", i + 1, NUM_RUNS);
    }
    println!("\nRust ONNX Runtime (CPU) Benchmark complete!");

    // Calculate statistics
    let avg_duration = total_duration.as_secs_f64() / NUM_RUNS as f64;
    durations.sort();
    let median_duration = durations[NUM_RUNS / 2].as_secs_f64();
    
    // Print results
    println!("\n--- Benchmark Results ---");
    println!("Total time: {:.2?}", total_duration);
    println!("Average time per inference: {:.2?} ms", avg_duration * 1000.0);
    println!("Median time per inference: {:.2?} ms", median_duration * 1000.0);
    println!("Throughput: {:.2} inferences/second", 1.0 / avg_duration);

    Ok(())
}

fn main() {
    #[cfg(target_os = "macos")]
    {
        use std::panic;
        panic::set_hook(Box::new(|_| {
            // Custom panic handler
        }));
    }

    match run_rust_benchmark() {
        Ok(_) => println!("Benchmark initialization complete."),
        Err(e) => eprintln!("An error occurred: {}", e),
    }
}