#include <onnxruntime_cxx_api.h>
#include <chrono>
#include <vector>
#include <random>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cxxopts.hpp>

std::string ONNX_MODEL_PATH = "models/yolo11n.onnx";
int BATCH_SIZE = 1;
int INPUT_SIZE = 480;
int NUM_WARMUP = 10;
int NUM_RUNS = 100;

void parse_arguments(int argc, char* argv[]) {
    cxxopts::Options options("YoloV11_CPU_Benchmark", "Benchmarking YOLO model with ONNX Runtime");
    options.add_options()
        ("m,model", "Path to ONNX model", cxxopts::value<std::string>()->default_value(ONNX_MODEL_PATH))
        ("b,batch_size", "Batch size", cxxopts::value<int>()->default_value(std::to_string(BATCH_SIZE)))
        ("i,input_size", "Input size (image width/height)", cxxopts::value<int>()->default_value(std::to_string(INPUT_SIZE)))
        ("w,warmup", "Number of warm-up runs", cxxopts::value<int>()->default_value(std::to_string(NUM_WARMUP)))
        ("r,runs", "Number of benchmark runs", cxxopts::value<int>()->default_value(std::to_string(NUM_RUNS)))
        ("h,help", "Print usage");

    auto result = options.parse(argc, argv);

    if (result.count("help")) {
        std::cout << options.help() << std::endl;
        exit(0);
    }

    ONNX_MODEL_PATH = result["model"].as<std::string>();
    BATCH_SIZE = result["batch_size"].as<int>();
    INPUT_SIZE = result["input_size"].as<int>();
    NUM_WARMUP = result["warmup"].as<int>();
    NUM_RUNS = result["runs"].as<int>();
}

int main(int argc, char* argv[]) {
    parse_arguments(argc, argv);
    try {
        // 1. Initialize ONNX Runtime Environment
        std::cout << "\n\n==== Starting C++ ONNX YOLO obj-det Benchmark ====" << std::endl;
        
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "YoloV11_CPU_Benchmark");
        Ort::SessionOptions session_options;
        
        // Force CPU execution provider
        session_options.SetIntraOpNumThreads(4);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        // 2. Create Session and load model
        std::cout << "Loading ONNX model from: " << ONNX_MODEL_PATH << std::endl;
        Ort::Session session(env, ONNX_MODEL_PATH.c_str(), session_options);

        // 3. Prepare input data
        std::cout << "Creating synthetic input data..." << std::endl;
        
        const int64_t input_shape[] = {BATCH_SIZE, 3, INPUT_SIZE, INPUT_SIZE};
        const size_t input_size = BATCH_SIZE * 3 * INPUT_SIZE * INPUT_SIZE;
        
        // Generate random input data
        std::vector<float> input_data(input_size);
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        
        for (size_t i = 0; i < input_size; ++i) {
            input_data[i] = dist(gen);
        }

        // 4. Set up input tensor
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<const char*> input_names = {"images"};
        std::vector<const char*> output_names = {"output0"};  // Adjust based on your model
        
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, 
            input_data.data(), 
            input_size,
            input_shape, 
            4
        );

        // 5. Run test inference
        std::cout << "Running test inference..." << std::endl;
        auto output_tensors = session.Run(
            Ort::RunOptions{nullptr},
            input_names.data(),
            &input_tensor,
            1,
            output_names.data(),
            1
        );
        std::cout << "Test inference successful!" << std::endl;

        // 6. Warm-up runs
        std::cout << "\n--- Starting Benchmark ---" << std::endl;
        std::cout << "Performing " << NUM_WARMUP << " warm-up runs..." << std::endl;
        
        for (int i = 0; i < NUM_WARMUP; ++i) {
            session.Run(
                Ort::RunOptions{nullptr},
                input_names.data(),
                &input_tensor,
                1,
                output_names.data(),
                1
            );
            std::cout << "\rWarm-up progress: " << i + 1 << "/" << NUM_WARMUP << std::flush;
        }
        std::cout << "\nWarm-up complete!" << std::endl;

        // 7. Benchmark runs
        std::cout << "\nPerforming " << NUM_RUNS << " benchmark runs..." << std::endl;
        std::vector<double> durations;
        durations.reserve(NUM_RUNS);
        double total_duration = 0.0;

        for (int i = 0; i < NUM_RUNS; ++i) {
            auto start = std::chrono::high_resolution_clock::now();
            
            session.Run(
                Ort::RunOptions{nullptr},
                input_names.data(),
                &input_tensor,
                1,
                output_names.data(),
                1
            );
            
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration<double>(end - start).count();
            
            total_duration += duration;
            durations.push_back(duration);
            
            std::cout << "\rBenchmark progress: " << i + 1 << "/" << NUM_RUNS << std::flush;
        }
        std::cout << "\nC++ (CPU)Benchmark complete!" << std::endl;

        // 8. Calculate statistics
        double avg_duration = total_duration / NUM_RUNS;
        std::sort(durations.begin(), durations.end());
        double median_duration = durations[NUM_RUNS / 2];

        // 9. Print results
        std::cout << "\n--- C++ ONNX Runtime (CPU) Results ---" << std::endl;
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Total time: " << total_duration << " seconds" << std::endl;
        std::cout << "Average time per inference: " << avg_duration * 1000.0 << " ms" << std::endl;
        std::cout << "Median time per inference: " << median_duration * 1000.0 << " ms" << std::endl;
        std::cout << "Throughput: " << 1.0 / avg_duration << " inferences/second" << std::endl;
        std::cout << "=====================================================\n\n" << std::endl;

        return 0;
    }
    catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << std::endl;
        return 1;
    }
    catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}