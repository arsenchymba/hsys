# Matrix templates and kernel are defined in headers for instantiation by nvcc.
add_library(work2_core INTERFACE)
target_include_directories(work2_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(work2_core INTERFACE CUDA::cudart)
