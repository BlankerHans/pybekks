cmake_minimum_required(VERSION 3.18...3.30)
project(pybekks LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE nanobind_RESULT
)
if(NOT nanobind_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to locate nanobind CMake directory.")
endif()
find_package(nanobind CONFIG REQUIRED)

# Eigen3: prefer local third_party/eigen, then system Eigen3, else FetchContent
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen/Eigen/Core")
    message(STATUS "Using local Eigen headers from third_party/eigen")
    add_library(eigen_headers INTERFACE)
    target_include_directories(eigen_headers INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen")
    add_library(Eigen3::Eigen ALIAS eigen_headers)
else()
    find_package(Eigen3 3.4 QUIET NO_MODULE)
    if(NOT Eigen3_FOUND)
        include(FetchContent)
        FetchContent_Declare(
            eigen
            GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
            GIT_TAG 3.4.0
            GIT_SHALLOW TRUE
        )
        set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
        set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
        set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(eigen)
    endif()
endif()

nanobind_add_module(
    _core
    cpp/bekk_core.cpp
    cpp/bekk_hessian.cpp
    cpp/bindings.cpp
)

target_include_directories(_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cpp")
target_link_libraries(_core PRIVATE Eigen3::Eigen)

if(MSVC)
    target_compile_options(_core PRIVATE /O2 /W4)
else()
    target_compile_options(_core PRIVATE -O3 -Wall -Wextra)
endif()

install(TARGETS _core LIBRARY DESTINATION pybekks)
