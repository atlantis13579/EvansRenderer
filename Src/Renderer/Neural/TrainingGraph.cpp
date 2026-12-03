#include "Renderer/Neural/TrainingJob.h"
#include <stdexcept>

namespace Evans::Neural
{
    void WriteTrainingGraph(const JobOptions& options, const std::filesystem::path& modelSource)
    {
        if (!std::filesystem::is_regular_file(modelSource))
        {
            throw std::runtime_error("Missing Gaussian Splatting model source: " + modelSource.u8string());
        }
        const std::filesystem::path source = options.DataDirectory / "GaussianSplatting.graph";
        if (std::filesystem::absolute(modelSource).lexically_normal() !=
            std::filesystem::absolute(source).lexically_normal())
        {
            std::filesystem::copy_file(modelSource, source, std::filesystem::copy_options::overwrite_existing);
        }
        Json::Object tensors, inputs;
        for (const char* name : {"initial_means", "offset", "log_scales", "rotation", "opacity", "color", "eyes",
                                 "basis", "images", "pixel_coordinates"})
        {
            const std::string key = name;
            const bool trainable =
                key == "offset" || key == "log_scales" || key == "rotation" || key == "opacity" || key == "color";
            tensors[key] = Json::Object{{"file", key + ".npy"}, {"trainable", trainable}};
            inputs[key] = Json::Object{{"tensor", key}};
        }
        tensors["focal"] =
            Json::Object{{"shape", Json::Array{}}, {"data", Json::Array{options.Resolution * 1.2071067812}}};
        tensors["center"] = Json::Object{{"shape", Json::Array{}}, {"data", Json::Array{options.Resolution * 0.5}}};
        tensors["background"] =
            Json::Object{{"shape", Json::Array{1, 3}},
                         {"data", Json::Array{double(Background[0]), double(Background[1]), double(Background[2])}}};
        for (const char* name : {"focal", "center", "background"})
        {
            inputs[name] = Json::Object{{"tensor", name}};
        }
        inputs["view"] = Json::Object{{"random_indices", Json::Object{{"count", 1}, {"upper", options.Views}}}};
        inputs["pixels"] =
            Json::Object{{"random_indices", Json::Object{{"count", options.PixelBatch},
                                                         {"upper", options.Resolution * options.Resolution}}}};
        const Json config(Json::Object{
            {"format", "elman.training_graph"},
            {"version", 1},
            {"model", "GaussianSplatting.graph"},
            {"tensors", tensors},
            {"inputs", inputs},
            {"training", Json::Object{{"steps", options.Steps},
                                      {"backend", options.Backend},
                                      {"seed", 42},
                                      {"optimizer", "adam"},
                                      {"learning_rate", 0.025},
                                      {"clip_grad_norm", 1.0},
                                      {"log_every", 50},
                                      {"evaluation_batches", 16},
                                      {"cpu_threads", 8},
                                      {"require_loss_decrease", true}}},
            {"output", Json::Object{{"metrics", (options.DataDirectory / "training_metrics.json").u8string()},
                                    {"tensors", Json::Array{Json::Object{
                                                    {"file", (options.DataDirectory / "model.npy").u8string()},
                                                    {"values", Json::Object{{"gaussians", "model"}}}}}}}}});
        config.write((options.DataDirectory / "training.json").u8string());
    }
} // namespace Evans::Neural
