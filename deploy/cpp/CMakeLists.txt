cmake_minimum_required(VERSION 3.20)
project(fp_trt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(TENSORRT_ROOT "/home/pswaction/TensorRT-10.10.0.31" CACHE PATH "TensorRT SDK root")
if(NOT DEFINED CUDAToolkit_ROOT)
  set(CUDAToolkit_ROOT "/usr/local/cuda-12.6")
endif()
find_package(CUDAToolkit REQUIRED)

find_library(NVINFER_LIB nvinfer HINTS ${TENSORRT_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
find_library(NVONNXPARSER_LIB nvonnxparser HINTS ${TENSORRT_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
find_library(NVINFER_PLUGIN_LIB nvinfer_plugin HINTS ${TENSORRT_ROOT}/lib NO_DEFAULT_PATH REQUIRED)

set(CMAKE_BUILD_RPATH "${TENSORRT_ROOT}/lib;${CUDAToolkit_LIBRARY_DIR}")

add_library(fp_trt STATIC src/trt_runner.cpp)
target_include_directories(fp_trt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${TENSORRT_ROOT}/include)
target_link_libraries(fp_trt PUBLIC ${NVINFER_LIB} CUDA::cudart)
target_compile_options(fp_trt PRIVATE -O3 -Wall -Wextra)

add_executable(fp_trt_run tools/fp_trt_run.cpp)
target_link_libraries(fp_trt_run PRIVATE fp_trt)

add_executable(fp_trt_build tools/fp_trt_build.cpp)
target_link_libraries(fp_trt_build PRIVATE fp_trt ${NVONNXPARSER_LIB} ${NVINFER_PLUGIN_LIB})

find_path(FP_NVIDIA_INCLUDE_DIR foundation_pose_nvidia/c_api.h
  HINTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/include NO_DEFAULT_PATH REQUIRED)
find_library(FP_NVIDIA_LIBRARY foundation_pose_nvidia
  HINTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/build NO_DEFAULT_PATH REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)
find_package(Eigen3 REQUIRED NO_MODULE)
add_executable(fp_pipeline tools/fp_pipeline.cpp)
target_include_directories(fp_pipeline PRIVATE ${FP_NVIDIA_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(fp_pipeline PRIVATE ${FP_NVIDIA_LIBRARY} ${OpenCV_LIBS} Eigen3::Eigen)
set_target_properties(fp_pipeline PROPERTIES
  BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/build;${TENSORRT_ROOT}/lib;${CUDAToolkit_LIBRARY_DIR}")

find_path(REALSENSE_INCLUDE_DIR librealsense2/rs.hpp HINTS /usr/local/include /usr/include)
find_library(REALSENSE_LIBRARY realsense2 HINTS /usr/local/lib /usr/lib/x86_64-linux-gnu)
if(NOT REALSENSE_INCLUDE_DIR OR NOT REALSENSE_LIBRARY)
  message(FATAL_ERROR "librealsense2 not found (expected headers in /usr/local/include, lib in /usr/local/lib)")
endif()

add_library(fp_realtime_core STATIC
  src/sam2_seg.cpp
  src/realsense_camera.cpp
  src/fp_estimator.cpp
  src/pose_vis.cpp
  src/track_recovery.cpp
  src/scene_source.cpp)
target_include_directories(fp_realtime_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OpenCV_INCLUDE_DIRS}
  ${FP_NVIDIA_INCLUDE_DIR}
  ${REALSENSE_INCLUDE_DIR})
target_link_libraries(fp_realtime_core PUBLIC
  fp_trt
  ${OpenCV_LIBS}
  ${REALSENSE_LIBRARY}
  ${FP_NVIDIA_LIBRARY}
  Eigen3::Eigen
  CUDA::cudart)
target_compile_options(fp_realtime_core PRIVATE -O3 -Wall -Wextra)

add_executable(sam2_offline tools/sam2_offline.cpp)
target_link_libraries(sam2_offline PRIVATE fp_realtime_core)

add_executable(camera_probe tools/camera_probe.cpp)
target_link_libraries(camera_probe PRIVATE fp_realtime_core)

add_executable(fp_realtime_demo tools/fp_realtime_demo.cpp)
target_link_libraries(fp_realtime_demo PRIVATE fp_realtime_core)
set_target_properties(fp_realtime_demo PROPERTIES
  BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/build;${TENSORRT_ROOT}/lib;${CUDAToolkit_LIBRARY_DIR}")

add_executable(track_recovery_test tools/track_recovery_test.cpp)
target_link_libraries(track_recovery_test PRIVATE fp_realtime_core)
set_target_properties(track_recovery_test PROPERTIES
  BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/build;${TENSORRT_ROOT}/lib;${CUDAToolkit_LIBRARY_DIR}")
