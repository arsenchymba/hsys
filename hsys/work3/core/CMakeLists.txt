# Matrix templates and kernels are defined in headers for instantiation by nvcc.
add_library(work3_core INTERFACE)
target_include_directories(work3_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(work3_core INTERFACE CUDA::cudart)
