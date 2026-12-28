option(NVCR_BUILD_TESTS "Build NVCR tests" ON)
option(NVCR_BUILD_BENCHMARKS "Build NVCR microbenchmarks" OFF)
option(NVCR_BUILD_EXAMPLES "Build NVCR examples" ON)
option(NVCR_BUILD_CLI "Build the native nvcr command-line tool" ON)
option(NVCR_BUILD_REFERENCE_TOOLS "Build the developer-only Python reference launcher" OFF)
option(NVCR_FETCH_DEPENDENCIES "Download missing lightweight dependencies" OFF)
option(NVCR_ENABLE_TENSORRT "Build the TensorRT/CUDA backend" OFF)
option(NVCR_ENABLE_ONNXRUNTIME "Build the ONNX Runtime execution providers" OFF)
# On its own it needs only the CUDA toolkit to build and only an NVIDIA driver to run.
option(NVCR_ENABLE_CUDA "Build the cuda provider: NVCR's own kernels, without TensorRT (implied by NVCR_ENABLE_TENSORRT)" OFF)
if(NVCR_ENABLE_TENSORRT)
    set(NVCR_ENABLE_CUDA ON)
endif()
# Needs glslc and the Vulkan headers to build, and only a driver to run.
option(NVCR_ENABLE_VULKAN "Build the vulkan provider: nvcr.fx.v1 and nvcr.fx.v2 on GPUs of phones and others" OFF)
# The current umbrella target includes the DCVC-RT adapter when this is enabled.
option(NVCR_ENABLE_DCVC_RT "Enable the DCVC-RT codec adapter" ON)
option(NVCR_ENABLE_DCVC_UF "Build the native DCVC-UF fused CUDA provider and codec adapter" OFF)
set(NVCR_DCVCUF_SOURCE_ROOT "" CACHE PATH
    "Pinned Microsoft/DCVC checkout containing the DCVC-UF fused inference sources")
set(NVCR_DCVCUF_CUTLASS_ROOT "" CACHE PATH
    "Pinned CUTLASS checkout used by the DCVC-UF fused inference sources")
# Reserved for the future stream/manifest inspection tool.
option(NVCR_ENABLE_TOOLS "Build stream and manifest inspection tools" OFF)
# Enables libFuzzer targets under tests/fuzz/.
option(NVCR_ENABLE_FUZZING "Build libFuzzer fuzz targets" OFF)
option(NVCR_ENABLE_OPENCV "Enable optional OpenCV frame interoperability" OFF)
option(NVCR_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(NVCR_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

set(
    NVCR_DCVCRT_ROOT
    ""
    CACHE PATH
    "Default path to a working upstream DCVC-RT checkout for the developer reference tool")

set(
    NVCR_TENSORRT_ENGINE_DIR
    ""
    CACHE PATH
    "Directory containing built DCVC-RT TensorRT plans for integration tests")

set(
    NVCR_TENSORRT_ENGINE_DIRS
    ""
    CACHE STRING
    "Semicolon-separated additional DCVC-RT TensorRT engine directories for profile-matrix tests")

set(
    NVCR_ONNXRUNTIME_MODEL_DIR
    ""
    CACHE PATH
    "Directory containing exported DCVC-RT ONNX stages and entropy assets for ONNX Runtime tests")

set(
    NVCR_DCVCRT_720P_GOLDEN_INPUT
    ""
    CACHE FILEPATH
    "FourPeople 1280x720 YUV420P8 source used by the pinned I-frame golden test")

set(NVCR_CUDA_ARCH_SET "auto" CACHE STRING
    "CUDA architecture selection when CMAKE_CUDA_ARCHITECTURES is not set explicitly: \
'auto' detects this build machine's GPU (fastest build, single-GPU dev/local installs); \
'portable' builds a redistributable fat binary covering common Jetson and discrete \
RTX/datacenter GPU architectures (slower build, for release packaging). Pass an explicit \
-DCMAKE_CUDA_ARCHITECTURES=... to target something else entirely.")
set_property(CACHE NVCR_CUDA_ARCH_SET PROPERTY STRINGS auto portable)
