cmake_minimum_required(VERSION 3.22.1)

project(Evans VERSION 0.1.0 LANGUAGES CXX)

if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(APPLE)
    set(CMAKE_OBJCXX_STANDARD 17)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(CMAKE_OBJCXX_EXTENSIONS OFF)
endif()
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT EvansEditor)

get_filename_component(EVANS_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
find_package(Threads REQUIRED)
set(CMAKE_XCODE_ATTRIBUTE_OBJROOT "${EVANS_ROOT}/Intermediate/Xcode")
set(CMAKE_XCODE_ATTRIBUTE_SYMROOT "${EVANS_ROOT}/Intermediate/Xcode")
set(CMAKE_COMPILE_PDB_OUTPUT_DIRECTORY "${EVANS_ROOT}/Intermediate/PDB")
set(CMAKE_PDB_OUTPUT_DIRECTORY "${EVANS_ROOT}/Intermediate/PDB")

foreach(configuration Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER "${configuration}" configuration_upper)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${configuration_upper} "${EVANS_ROOT}/Intermediate/Lib/${configuration}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${configuration_upper} "${EVANS_ROOT}/Intermediate/Lib/${configuration}")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${configuration_upper} "${EVANS_ROOT}/Binaries/${configuration}")
endforeach()

# Reconfigure when sources are added or removed.
file(GLOB EVANS_NEURAL_SOURCES CONFIGURE_DEPENDS
    "${EVANS_ROOT}/Src/Renderer/Neural/*.cpp")
add_library(EvansNeuralCore STATIC ${EVANS_NEURAL_SOURCES})
target_include_directories(EvansNeuralCore PUBLIC "${EVANS_ROOT}/Src")

file(GLOB_RECURSE EVANS_EDITOR_SOURCES CONFIGURE_DEPENDS
    "${EVANS_ROOT}/Src/*.cpp"
    "${EVANS_ROOT}/Src/*.mm")
list(FILTER EVANS_EDITOR_SOURCES EXCLUDE REGEX "/Renderer/Neural/")
if(APPLE)
    list(FILTER EVANS_EDITOR_SOURCES EXCLUDE REGEX "/Rasterizer/MetalRasterRHIStub\\.cpp$")
else()
    list(FILTER EVANS_EDITOR_SOURCES EXCLUDE REGEX "\\.mm$")
endif()
if(NOT WIN32)
    list(FILTER EVANS_EDITOR_SOURCES EXCLUDE REGEX
        "/Renderer/Vulkan/Vulkan(ContactShadows|ForwardPlus|ClusteredForward|GlslCompiler|ShaderCompiler)\\.cpp$|/Editor/(EditorPresenter(DX11|DX12|OpenGLES|Vulkan)|ImguiRender(DX11|DX12|OpenGLES|Vulkan))\\.cpp$")
endif()
if(NOT WIN32 AND NOT APPLE)
    list(FILTER EVANS_EDITOR_SOURCES EXCLUDE REGEX
        "/Editor/(EditorPresenter|Imgui|TechniqueControls|NeuralPanel|LightmapPanel|HairControls|DragonControls|VolumeControls)\\.cpp$")
endif()
add_executable(EvansEditor ${EVANS_EDITOR_SOURCES})

target_include_directories(EvansEditor PRIVATE "${EVANS_ROOT}/Src")
target_compile_features(EvansEditor PRIVATE cxx_std_17)
target_compile_definitions(EvansEditor PRIVATE
    EVANS_RENDERER_STATIC
    EVANS_NANITE_CACHE_DIRECTORY="${EVANS_ROOT}/Intermediate/Nanite"
    EVANS_SHADER_SOURCE_DIRECTORY="${EVANS_ROOT}/Src/Shaders"
)
target_link_libraries(EvansEditor PRIVATE Threads::Threads EvansNeuralCore)
if(MSVC)
    target_compile_options(EvansEditor PRIVATE /W4 /permissive-)
else()
    target_compile_options(EvansEditor PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(WIN32)
    set_target_properties(EvansEditor PROPERTIES WIN32_EXECUTABLE TRUE)
    target_compile_definitions(EvansEditor PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_link_libraries(EvansEditor PRIVATE d3d11 d3d12 d3dcompiler dxgi gdi32 ole32 shell32 user32 windowscodecs)
    include("${CMAKE_CURRENT_LIST_DIR}/VulkanRuntimeCompiler.cmake")
    include("${CMAKE_CURRENT_LIST_DIR}/DX12RuntimeCompiler.cmake")

    # Browser updates can remove the system ANGLE runtime. A supplied standalone
    # runtime keeps both the renderer and editor presenter independent of it.
    set(EVANS_ANGLE_RUNTIME_DIR "" CACHE PATH "Directory containing standalone ANGLE runtime DLLs")
    if(EVANS_ANGLE_RUNTIME_DIR)
        foreach(runtime libEGL.dll libGLESv2.dll)
            if(NOT EXISTS "${EVANS_ANGLE_RUNTIME_DIR}/${runtime}")
                message(FATAL_ERROR "Missing ANGLE runtime: ${EVANS_ANGLE_RUNTIME_DIR}/${runtime}")
            endif()
            add_custom_command(TARGET EvansEditor POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${EVANS_ANGLE_RUNTIME_DIR}/${runtime}"
                    "$<TARGET_FILE_DIR:EvansEditor>/${runtime}"
                VERBATIM
            )
        endforeach()
    endif()
elseif(APPLE)
    target_link_libraries(EvansEditor PRIVATE
        "-framework Cocoa"
        "-framework CoreGraphics"
        "-framework Foundation"
        "-framework ImageIO"
        "-framework Metal"
        "-framework QuartzCore"
    )
endif()
