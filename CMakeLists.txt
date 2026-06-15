cmake_minimum_required(VERSION 3.20)

list(APPEND CMAKE_PREFIX_PATH "/usr/local/cuda")

project(Prism_GPU LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dependencies/TMAVideoEncoder/CMakeLists.txt")
  add_subdirectory(dependencies/TMAVideoEncoder)
else()
  message(FATAL_ERROR "TMAVideoEncoder submodule is missing. Run: git submodule update --init dependencies/TMAVideoEncoder")
endif()

set(CAPTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/capture")

add_library(BA10_converters STATIC
  ${CAPTURE_DIR}/BA10_converters.cu
  ${CAPTURE_DIR}/BA10_converters.h
  ${CAPTURE_DIR}/BA10_to_BGR8_kernel.h
  ${CAPTURE_DIR}/BA10_to_NV12_kernel.h
  ${CAPTURE_DIR}/BA10_to_RGB16_kernel_function.h
  ${CAPTURE_DIR}/BA10_to_RGB8_kernel.h
)

target_include_directories(BA10_converters PUBLIC
  ${CAPTURE_DIR}
)

add_library(fieldcam_clipper STATIC
  ${CAPTURE_DIR}/BufferPool.cu
  ${CAPTURE_DIR}/BufferPool.h
  ${CAPTURE_DIR}/Clipper.cu
  ${CAPTURE_DIR}/Clipper.h
  ${CAPTURE_DIR}/TSQueue.tcc
)

target_include_directories(fieldcam_clipper PUBLIC
  ${CAPTURE_DIR}
)

target_link_libraries(fieldcam_clipper PUBLIC
  BA10_converters
  TMAEncoder
  Threads::Threads
)

if(UNIX AND NOT APPLE)
  target_link_libraries(fieldcam_clipper PUBLIC v4l2)
endif()
