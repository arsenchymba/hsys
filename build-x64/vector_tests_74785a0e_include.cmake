if(EXISTS "C:/work1_cuda/build-x64/vector_tests.exe")
  if(NOT EXISTS "C:/work1_cuda/build-x64/vector_tests_74785a0e_tests.cmake" OR
     NOT "C:/work1_cuda/build-x64/vector_tests_74785a0e_tests.cmake" IS_NEWER_THAN "C:/work1_cuda/build-x64/vector_tests.exe" OR
     NOT "C:/work1_cuda/build-x64/vector_tests_74785a0e_tests.cmake" IS_NEWER_THAN "${CMAKE_CURRENT_LIST_FILE}")
    include("C:/work1_cuda/build-x64/vector_tests_74785a0e_discovery.cmake")
  endif()
endif()
if(EXISTS "C:/work1_cuda/build-x64/vector_tests_74785a0e_tests.cmake")
  include("C:/work1_cuda/build-x64/vector_tests_74785a0e_tests.cmake")
else()
  add_test(vector_tests_NOT_BUILT vector_tests_NOT_BUILT)
endif()
