add_executable(nvcr_cli live.cpp main.cpp)
set_target_properties(nvcr_cli PROPERTIES OUTPUT_NAME nvcr)
target_link_libraries(nvcr_cli PRIVATE NVCR::nvcr)
nvcr_set_project_warnings(nvcr_cli)

if(NVCR_ENABLE_CUDA OR NVCR_ENABLE_DCVC_UF)
    target_link_libraries(nvcr_cli PRIVATE ${NVCR_CUDA_RUNTIME})
    target_compile_definitions(nvcr_cli PRIVATE NVCR_MEASUREMENT_CUDA=1)
endif()
