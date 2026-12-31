cmake_minimum_required(VERSION 3.20)
project(breakbone-cli VERSION 0.2.3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BREAKBONE_BUILD_TESTS "Build breakbone-cli unit tests" ON)

find_package(Threads REQUIRED)

add_library(breakbone_warnings INTERFACE)
if(MSVC)
    target_compile_options(breakbone_warnings INTERFACE /W4 /permissive-)
else()
    target_compile_options(breakbone_warnings INTERFACE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

add_library(breakbone_core STATIC
    include/breakbone/audio_io.h
    include/breakbone/decompiler.h
    include/breakbone/midi.h
    include/breakbone/output_paths.h
    include/breakbone/sha256.h
    src/audio_io.cpp
    src/decompiler.cpp
    src/gemm.h
    src/midi.cpp
    src/output_paths.cpp
    src/refiner.cpp
    src/sha256.cpp
    src/stft.h
    src/tempo.cpp
    src/transcriber.cpp
    src/weights.cpp
    src/weights.h
)

target_include_directories(breakbone_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_include_directories(breakbone_core SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/pocketfft)

target_link_libraries(breakbone_core
    PUBLIC Threads::Threads
    PRIVATE breakbone_warnings
)

if(APPLE)
    target_compile_definitions(breakbone_core PRIVATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(breakbone_core PRIVATE "-framework Accelerate")
elseif(MSVC)
    target_compile_options(breakbone_core PRIVATE /arch:AVX2)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2 -mfma" BREAKBONE_HAS_AVX2_FMA)
    if(BREAKBONE_HAS_AVX2_FMA)
        target_compile_options(breakbone_core PRIVATE -mavx2 -mfma)
    endif()
endif()

add_executable(breakbone src/main.cpp)
target_link_libraries(breakbone PRIVATE breakbone_core breakbone_warnings)
target_compile_definitions(breakbone PRIVATE BREAKBONE_CLI_VERSION="${PROJECT_VERSION}")

include(GNUInstallDirs)
install(TARGETS breakbone RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

if(BREAKBONE_BUILD_TESTS)
    enable_testing()
    add_executable(breakbone_tests tests/test_breakbone.cpp)
    target_link_libraries(breakbone_tests PRIVATE breakbone_core breakbone_warnings)
    add_test(NAME breakbone_tests COMMAND breakbone_tests)
endif()
