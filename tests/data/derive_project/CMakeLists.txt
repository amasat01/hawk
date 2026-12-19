# A program that includes the derivative of a kernel written by hawk_derive into the build tree.
cmake_minimum_required(VERSION 3.20)
project(derive_project LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 23)
include("${HAWK_CMAKE_DIR}/HawkDerive.cmake")

add_executable(program main.cpp)
# The numerics library's headers are on the target's include path, as a program that builds against the library has them.
# The kernel's own header sits in an include directory of the target, apart from the kernel's file.
target_include_directories(program PRIVATE "${LIBRARY_HEADERS}" "${CONTRACT_HEADERS}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
hawk_derive(TARGET program SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kernel.h" KERNEL scaling::cubic WRT x
            PYTHON "${HAWK_PYTHON}")
