cmake_minimum_required(VERSION 3.22)
project(fe_fold_native LANGUAGES CXX)

find_package(CGAL 5.6 EXACT REQUIRED)
find_library(MPFI_LIBRARY mpfi REQUIRED)
find_path(MPFI_INCLUDE_DIR mpfi.h REQUIRED)

add_executable(fe-fold-cgal cgal.cpp)
target_compile_features(fe-fold-cgal PRIVATE cxx_std_17)
target_compile_definitions(fe-fold-cgal PRIVATE CGAL_USE_MPFI)
target_include_directories(fe-fold-cgal PRIVATE "${MPFI_INCLUDE_DIR}")
target_link_libraries(fe-fold-cgal PRIVATE CGAL::CGAL "${MPFI_LIBRARY}")
