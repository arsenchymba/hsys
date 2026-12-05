add_executable(matrix_tests src/matrix_tests.cu src/test_main.cpp)
target_link_libraries(matrix_tests PRIVATE work2_core Eigen3::Eigen GTest::gtest)

# One process for all Google Test cases to avoid hundreds of GPU initializations.
add_test(NAME work2_matrix_tests COMMAND matrix_tests)
