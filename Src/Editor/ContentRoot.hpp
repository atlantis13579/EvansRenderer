#pragma once

#include <filesystem>

namespace Evans::Editor
{

    [[nodiscard]] std::filesystem::path ResolveContentRoot();

} // namespace Evans::Editor
