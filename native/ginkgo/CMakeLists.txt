cmake_minimum_required(VERSION 3.22)
project(neofoam_fem_ginkgo LANGUAGES CXX)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)
find_package(nanobind CONFIG REQUIRED)
find_package(Ginkgo CONFIG REQUIRED)

nanobind_add_module(_neofoam_fem_ginkgo bridge.cpp)
target_compile_features(_neofoam_fem_ginkgo PRIVATE cxx_std_17)
target_link_libraries(_neofoam_fem_ginkgo PRIVATE Ginkgo::ginkgo)
target_compile_definitions(_neofoam_fem_ginkgo PRIVATE
    FEM_GINKGO_WITH_OMP=$<BOOL:${GINKGO_BUILD_OMP}>
)
