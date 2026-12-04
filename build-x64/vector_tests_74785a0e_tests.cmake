add_test([=[VectorExtra.EmptyVectors]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=VectorExtra.EmptyVectors]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[VectorExtra.EmptyVectors]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:39]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[VectorExtra.RejectsDifferentSizes]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=VectorExtra.RejectsDifferentSizes]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[VectorExtra.RejectsDifferentSizes]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:44]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[VectorExtra.CopySharesStorage]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=VectorExtra.CopySharesStorage]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[VectorExtra.CopySharesStorage]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:49]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[DataMemory.DeepCopiesAndMoves]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=DataMemory.DeepCopiesAndMoves]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[DataMemory.DeepCopiesAndMoves]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:56]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[RequiredSizes/VectorAddition.MatchesEigen/1]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=RequiredSizes/VectorAddition.MatchesEigen/0]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[RequiredSizes/VectorAddition.MatchesEigen/1]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:15]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[RequiredSizes/VectorAddition.MatchesEigen/2]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=RequiredSizes/VectorAddition.MatchesEigen/1]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[RequiredSizes/VectorAddition.MatchesEigen/2]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:15]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[RequiredSizes/VectorAddition.MatchesEigen/3]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=RequiredSizes/VectorAddition.MatchesEigen/2]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[RequiredSizes/VectorAddition.MatchesEigen/3]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:15]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[RequiredSizes/VectorAddition.MatchesEigen/127]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=RequiredSizes/VectorAddition.MatchesEigen/3]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[RequiredSizes/VectorAddition.MatchesEigen/127]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:15]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[RequiredSizes/VectorAddition.MatchesEigen/128]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=RequiredSizes/VectorAddition.MatchesEigen/4]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[RequiredSizes/VectorAddition.MatchesEigen/128]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:15]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[RequiredSizes/VectorAddition.MatchesEigen/129]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=RequiredSizes/VectorAddition.MatchesEigen/5]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[RequiredSizes/VectorAddition.MatchesEigen/129]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:15]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[RequiredSizes/VectorAddition.MatchesEigen/512]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=RequiredSizes/VectorAddition.MatchesEigen/6]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[RequiredSizes/VectorAddition.MatchesEigen/512]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:15]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[RequiredSizes/VectorAddition.MatchesEigen/1024]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=RequiredSizes/VectorAddition.MatchesEigen/7]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[RequiredSizes/VectorAddition.MatchesEigen/1024]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:15]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
add_test([=[RequiredSizes/VectorAddition.MatchesEigen/1029]=]  C:/work1_cuda/build-x64/vector_tests.exe [==[--gtest_filter=RequiredSizes/VectorAddition.MatchesEigen/8]==] --gtest_also_run_disabled_tests)
set_tests_properties([=[RequiredSizes/VectorAddition.MatchesEigen/1029]=]
  PROPERTIES
    
    DEF_SOURCE_LINE [==[C:\work1_cuda\tests\vector_tests.cu:15]==]
    WORKING_DIRECTORY [==[C:/work1_cuda/build-x64]==]
    SKIP_REGULAR_EXPRESSION [==[\[  SKIPPED \]]==]
    
)
set(vector_tests_TESTS [==[VectorExtra.EmptyVectors]==] [==[VectorExtra.RejectsDifferentSizes]==] [==[VectorExtra.CopySharesStorage]==] [==[DataMemory.DeepCopiesAndMoves]==] [==[RequiredSizes/VectorAddition.MatchesEigen/1]==] [==[RequiredSizes/VectorAddition.MatchesEigen/2]==] [==[RequiredSizes/VectorAddition.MatchesEigen/3]==] [==[RequiredSizes/VectorAddition.MatchesEigen/127]==] [==[RequiredSizes/VectorAddition.MatchesEigen/128]==] [==[RequiredSizes/VectorAddition.MatchesEigen/129]==] [==[RequiredSizes/VectorAddition.MatchesEigen/512]==] [==[RequiredSizes/VectorAddition.MatchesEigen/1024]==] [==[RequiredSizes/VectorAddition.MatchesEigen/1029]==])
