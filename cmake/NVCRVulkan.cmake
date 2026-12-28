# The vulkan provider. Its shaders are compiled here and become part of the library; the Vulkan loader is opened at run time.
find_program(NVCR_GLSLC glslc HINTS "${ANDROID_NDK}/shader-tools/${ANDROID_HOST_TAG}" "$ENV{VULKAN_SDK}/bin"
    DOC "The GLSL compiler of shaderc, from the Android NDK or a Vulkan SDK" REQUIRED NO_CMAKE_FIND_ROOT_PATH)
find_path(NVCR_VULKAN_INCLUDE_DIR vulkan/vulkan.h HINTS "$ENV{VULKAN_SDK}/include" REQUIRED)

set(NVCR_VULKAN_DIR "${PROJECT_SOURCE_DIR}/src/provider/vulkan")
set(NVCR_VULKAN_SPIRV_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/vulkan")
file(MAKE_DIRECTORY "${NVCR_VULKAN_SPIRV_DIR}")
file(GLOB NVCR_VULKAN_INCLUDED CONFIGURE_DEPENDS "${NVCR_VULKAN_DIR}/shaders/*.glsl")
set(NVCR_VULKAN_SPIRV)
function(nvcr_add_shader name source)
    # -O0: the optimizer can reorder what the shaders' error bounds are about. Drivers optimize anyway.
    add_custom_command(
        OUTPUT "${NVCR_VULKAN_SPIRV_DIR}/${name}.inc"
        COMMAND "${NVCR_GLSLC}" --target-env=vulkan1.1 -O0 -mfmt=c ${ARGN}
            "${NVCR_VULKAN_DIR}/shaders/${source}.comp" -o "${NVCR_VULKAN_SPIRV_DIR}/${name}.inc"
        DEPENDS "${NVCR_VULKAN_DIR}/shaders/${source}.comp" ${NVCR_VULKAN_INCLUDED}
        VERBATIM)
    set(NVCR_VULKAN_SPIRV ${NVCR_VULKAN_SPIRV} "${NVCR_VULKAN_SPIRV_DIR}/${name}.inc" PARENT_SCOPE)
endfunction()
foreach(pass quick fix)
    foreach(group 1 2 4)
        nvcr_add_shader(${pass}_curve${group} gemm8_${pass} -DWINDOWS=32 -DG=${group} "-DRES=(-1)")
    endforeach()
    foreach(residuals 0 1 2)
        nvcr_add_shader(${pass}_wide${residuals} gemm8_${pass} -DWINDOWS=32 -DG=1 -DRES=${residuals})
    endforeach()
endforeach()
nvcr_add_shader(quick_last_bytes gemm8_last -DWINDOWS=32 -DNUMBERS_OUT=0)
nvcr_add_shader(quick_last_numbers gemm8_last -DWINDOWS=32 -DNUMBERS_OUT=1)
foreach(shader gemm8_plain depthwise8 rescale digits gemm depthwise3x3 integers move host_load host_store)
    nvcr_add_shader(${shader} ${shader})
endforeach()

target_sources(
    nvcr
    PRIVATE
        src/provider/vulkan/device.cpp
        src/provider/vulkan/fx_executor.cpp
        src/provider/vulkan/self_test.cpp
        src/provider/vulkan/session.cpp
        src/provider/vulkan/shaders.cpp
        ${NVCR_VULKAN_SPIRV})
set_source_files_properties(
    src/provider/vulkan/shaders.cpp PROPERTIES
        INCLUDE_DIRECTORIES "${NVCR_VULKAN_SPIRV_DIR}"
        OBJECT_DEPENDS "${NVCR_VULKAN_SPIRV}")
target_include_directories(nvcr SYSTEM PRIVATE "${NVCR_VULKAN_INCLUDE_DIR}")
target_link_libraries(nvcr PRIVATE ${CMAKE_DL_LIBS})
target_compile_definitions(nvcr PRIVATE NVCR_HAS_VULKAN=1)
