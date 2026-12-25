add_executable(nvcr_cli main.cpp)
set_target_properties(nvcr_cli PROPERTIES OUTPUT_NAME nvcr)
target_link_libraries(nvcr_cli PRIVATE NVCR::nvcr)
nvcr_set_project_warnings(nvcr_cli)
if(BUILD_SHARED_LIBS)  # the installed command finds libnvcr.so wherever the prefix is moved to
    file(RELATIVE_PATH nvcr_bin_to_lib "/${CMAKE_INSTALL_BINDIR}" "/${CMAKE_INSTALL_LIBDIR}")
    set_property(TARGET nvcr_cli APPEND PROPERTY INSTALL_RPATH "$ORIGIN/${nvcr_bin_to_lib}")
endif()

if(NVCR_ENABLE_CUDA OR NVCR_ENABLE_DCVC_UF)
    target_link_libraries(nvcr_cli PRIVATE ${NVCR_CUDA_RUNTIME})
    target_compile_definitions(nvcr_cli PRIVATE NVCR_MEASUREMENT_CUDA=1)
endif()
