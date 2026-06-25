cmake_minimum_required(VERSION 3.20)

list(APPEND CMAKE_PREFIX_PATH "/usr/local/cuda")

project(Prism_GPU LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

option(PRISM_GPU_BUILD_TESTS "Build Prism_GPU tests" ON)
option(PRISM_GPU_BUILD_ENCODER_CONTRACT_TEST "Build TMAVideoEncoder API contract test" OFF)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dependencies/TMAVideoEncoder/CMakeLists.txt")
  add_subdirectory(dependencies/TMAVideoEncoder)
else()
  message(FATAL_ERROR "TMAVideoEncoder submodule is missing. Run: git submodule update --init dependencies/TMAVideoEncoder")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dependencies/Parallax/CMakeLists.txt")
  set(PARALLAX_GSTREAMER OFF CACHE BOOL "" FORCE)
  set(PARALLAX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  add_subdirectory(dependencies/Parallax)
else()
  message(FATAL_ERROR "Parallax submodule is missing. Run: git submodule update --init dependencies/Parallax")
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

add_library(prism_gpu_core INTERFACE)

target_include_directories(prism_gpu_core INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(prism_gpu_core INTERFACE
  parallax_core
)

if(PRISM_GPU_BUILD_TESTS)
  enable_testing()

  add_executable(test_clipper_nv12_adapter
    tests/test_clipper_nv12_adapter.cpp
  )
  target_include_directories(test_clipper_nv12_adapter PRIVATE
    ${CAPTURE_DIR}
  )
  target_link_libraries(test_clipper_nv12_adapter PRIVATE prism_gpu_core)
  add_test(NAME test_clipper_nv12_adapter COMMAND test_clipper_nv12_adapter)

  if(PRISM_GPU_BUILD_ENCODER_CONTRACT_TEST)
    add_executable(test_tma_encoder_contract
      tests/test_tma_encoder_contract.cpp
    )
    target_link_libraries(test_tma_encoder_contract PRIVATE TMAEncoder)
    add_test(NAME test_tma_encoder_contract COMMAND test_tma_encoder_contract)
  endif()
endif()
