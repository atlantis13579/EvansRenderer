#pragma once

#include <optional>
#include <string>
#include <vector>

namespace Evans::Editor
{
    std::optional<int> RunRenderProfileCommand(const std::vector<std::string>& arguments);
    std::optional<int> RunShaderCacheCommand(const std::vector<std::string>& arguments);
}
