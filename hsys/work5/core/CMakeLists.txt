add_library(work5_reduction STATIC src/reduction.cu)
target_include_directories(work5_reduction PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(work5_reduction PUBLIC CUDA::cudart)
set_target_properties(work5_reduction PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
