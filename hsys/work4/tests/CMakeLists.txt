find_package(Eigen3 CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)

add_executable(matrix_tests src/matrix_tests.cu src/test_main.cpp)
target_link_libraries(matrix_tests PRIVATE work4_core Eigen3::Eigen GTest::gtest)

# One process for all Google Test cases to avoid hundreds of GPU initializations.
add_test(NAME work4_matrix_tests COMMAND matrix_tests)
