# Optional CMake build (same result as build.sh / build.bat):
#   cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build --config Release
cmake_minimum_required(VERSION 3.16)
project(cricket_features CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(OpenMP REQUIRED)
add_library(cricket_features SHARED src/cricket_features.cpp)
target_include_directories(cricket_features PUBLIC include)
target_link_libraries(cricket_features PRIVATE OpenMP::OpenMP_CXX)
if(MSVC)
  target_compile_options(cricket_features PRIVATE /fp:precise)
else()
  target_compile_options(cricket_features PRIVATE -ffp-contract=off)
endif()
set_target_properties(cricket_features PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/build
  LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/build)
