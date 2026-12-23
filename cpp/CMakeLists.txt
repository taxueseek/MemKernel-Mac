cmake_minimum_required(VERSION 3.18)
project(memkernel_cpp LANGUAGES C CXX)

option(MK_BUILD_PYTHON "Build Python nanobind module" ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(_DEFAULT_LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../llama.cpp" ABSOLUTE)
set(LLAMA_CPP_DIR "${_DEFAULT_LLAMA_DIR}" CACHE PATH "Path to local llama.cpp fork")
if(WIN32)
    set(_DEFAULT_LLAMA_BUILD_DIR "${LLAMA_CPP_DIR}/build-memkernel-win")
elseif(APPLE)
    set(_DEFAULT_LLAMA_BUILD_DIR "${LLAMA_CPP_DIR}/build-memkernel-mac")
else()
    set(_DEFAULT_LLAMA_BUILD_DIR "${LLAMA_CPP_DIR}/build-memkernel")
endif()
set(LLAMA_CPP_BUILD_DIR "${_DEFAULT_LLAMA_BUILD_DIR}" CACHE PATH "Path to built llama.cpp directory")

set(LLAMA_BIN_DIR "${LLAMA_CPP_BUILD_DIR}/bin")
set(_LLAMA_LIB_HINTS
    "${LLAMA_BIN_DIR}"
    "${LLAMA_BIN_DIR}/Release"
    "${LLAMA_CPP_BUILD_DIR}/src"
    "${LLAMA_CPP_BUILD_DIR}/src/Release"
    "${LLAMA_CPP_BUILD_DIR}/ggml/src"
    "${LLAMA_CPP_BUILD_DIR}/ggml/src/Release"
)
find_library(LLAMA_LIB llama PATHS ${_LLAMA_LIB_HINTS} NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIB ggml PATHS ${_LLAMA_LIB_HINTS} NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIB ggml-base PATHS ${_LLAMA_LIB_HINTS} NO_DEFAULT_PATH REQUIRED)

# Platform-specific system libraries (zero third-party runtime DLLs on Windows)
set(MK_SYS_LIBS "")
if(WIN32)
    list(APPEND MK_SYS_LIBS winhttp)
elseif(APPLE)
    list(APPEND MK_SYS_LIBS pthread)
else()
    list(APPEND MK_SYS_LIBS pthread dl)
endif()

if(APPLE)
    set(_MK_RPATH_ORIGIN "@loader_path")
else()
    set(_MK_RPATH_ORIGIN "$ORIGIN")
endif()

# Core object library shared by both C11 `memkernel` DLL/SO and Python `_native` extension
set(MK_CORE_SOURCES
    src/mk_llama.cpp
    src/mk_text.cpp
    src/mk_npz.cpp
    src/mk_store.cpp
    src/mk_llm.cpp
    src/mk_ops.cpp
    src/mk_session.cpp
    third_party/miniz/miniz.c
    "${LLAMA_CPP_DIR}/vendor/hash/sha256/sha256.c"
)

# On Windows and macOS, libllama may not export internal src/unicode.cpp helpers used by mk_text.cpp.
if(WIN32 OR APPLE)
    list(APPEND MK_CORE_SOURCES
        "${LLAMA_CPP_DIR}/src/unicode.cpp"
        "${LLAMA_CPP_DIR}/src/unicode-data.cpp"
    )
endif()

add_library(memkernel_core OBJECT ${MK_CORE_SOURCES})
target_include_directories(memkernel_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniz"
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)
target_include_directories(memkernel_core PRIVATE
    "${LLAMA_CPP_DIR}/src"
    "${LLAMA_CPP_DIR}/vendor"
    "${LLAMA_CPP_DIR}/vendor/hash"
)
target_compile_definitions(memkernel_core PRIVATE
    MINIZ_NO_STDIO
    MINIZ_NO_ARCHIVE_APIS
    MINIZ_NO_TIME
    MINIZ_NO_ZLIB_COMPATIBLE_NAMES
)
file(READ "${LLAMA_CPP_DIR}/include/llama.h" _LLAMA_H_CONTENT)
string(FIND "${_LLAMA_H_CONTENT}" "llama_set_stream_priority" _HAS_STREAM_PRIO)
if(NOT _HAS_STREAM_PRIO EQUAL -1)
    target_compile_definitions(memkernel_core PRIVATE MK_HAS_STREAM_PRIORITY=1)
endif()
if(WIN32)
    target_compile_definitions(memkernel_core PUBLIC
        NOMINMAX
        WIN32_LEAN_AND_MEAN
        _CRT_SECURE_NO_WARNINGS
    )
endif()
if(MSVC)
    # Remove CMake's default global /W3 so third-party sources can use /w cleanly without D9025 warnings
    string(REGEX REPLACE "/W[0-4]" "" CMAKE_C_FLAGS "${CMAKE_C_FLAGS}")
    string(REGEX REPLACE "/W[0-4]" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    target_compile_options(memkernel_core PRIVATE /utf-8 /bigobj)
    set_source_files_properties(
        src/mk_llama.cpp
        src/mk_text.cpp
        src/mk_npz.cpp
        src/mk_store.cpp
        src/mk_llm.cpp
        src/mk_ops.cpp
        src/mk_session.cpp
        PROPERTIES COMPILE_OPTIONS "/W3"
    )
    set_source_files_properties(
        third_party/miniz/miniz.c
        "${LLAMA_CPP_DIR}/vendor/hash/sha256/sha256.c"
        "${LLAMA_CPP_DIR}/src/unicode.cpp"
        "${LLAMA_CPP_DIR}/src/unicode-data.cpp"
        PROPERTIES COMPILE_OPTIONS "/w"
    )
else()
    target_compile_options(memkernel_core PRIVATE -Wall -Wextra -Wno-unused-parameter)
    set_source_files_properties(
        third_party/miniz/miniz.c
        "${LLAMA_CPP_DIR}/vendor/hash/sha256/sha256.c"
        "${LLAMA_CPP_DIR}/src/unicode.cpp"
        "${LLAMA_CPP_DIR}/src/unicode-data.cpp"
        PROPERTIES COMPILE_OPTIONS "-w"
    )
endif()

# Shared C11 ABI library (`memkernel.dll` on Windows, `libmemkernel.so` on Linux)
add_library(memkernel SHARED
    src/mk_capi.cpp
    $<TARGET_OBJECTS:memkernel_core>
)
target_compile_definitions(memkernel PRIVATE MK_BUILDING_DLL)
target_include_directories(memkernel PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)
target_include_directories(memkernel PRIVATE
    "${LLAMA_CPP_DIR}/vendor"
)
target_link_libraries(memkernel PUBLIC
    "${LLAMA_LIB}"
    "${GGML_LIB}"
    "${GGML_BASE_LIB}"
    ${MK_SYS_LIBS}
)
if(MSVC)
    target_compile_options(memkernel PRIVATE /utf-8 /W3)
    target_compile_definitions(memkernel PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(memkernel PRIVATE -Wall -Wextra -Wno-unused-parameter)
    set_target_properties(memkernel PROPERTIES
        BUILD_RPATH "${_MK_RPATH_ORIGIN}:${LLAMA_BIN_DIR}"
        INSTALL_RPATH "${_MK_RPATH_ORIGIN}:${LLAMA_BIN_DIR}"
    )
endif()
set_target_properties(memkernel PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

# Pure C11 ABI smoke & concurrency test (verifies include/memkernel.h contains zero C++ types)
add_executable(test_capi tests/test_capi.c)
target_link_libraries(test_capi PRIVATE memkernel)
if(WIN32)
    target_link_libraries(test_capi PRIVATE ws2_32)
    target_compile_definitions(test_capi PRIVATE _CRT_SECURE_NO_WARNINGS)
    if(MSVC)
        target_compile_options(test_capi PRIVATE /utf-8 /W4 /WX)
    else()
        target_compile_options(test_capi PRIVATE -Wall -Wextra -Werror -Wpedantic)
    endif()
else()
    target_link_libraries(test_capi PRIVATE pthread m)
    target_compile_options(test_capi PRIVATE -Wall -Wextra -Werror -Wpedantic)
    set_target_properties(test_capi PROPERTIES
        BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}:${LLAMA_BIN_DIR}"
    )
endif()
set_target_properties(test_capi PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

# Python nanobind module (`memkernel._native`)
if(MK_BUILD_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE NB_DIR
        RESULT_VARIABLE NB_RC
    )
    if(NOT NB_RC EQUAL 0)
        message(FATAL_ERROR "nanobind not found for ${Python_EXECUTABLE}")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_native
        bindings/py_memkernel.cpp
        $<TARGET_OBJECTS:memkernel_core>
    )
    target_include_directories(_native PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${LLAMA_CPP_DIR}/include"
        "${LLAMA_CPP_DIR}/ggml/include"
        "${LLAMA_CPP_DIR}/vendor"
    )
    target_link_libraries(_native PRIVATE
        "${LLAMA_LIB}"
        "${GGML_LIB}"
        "${GGML_BASE_LIB}"
        ${MK_SYS_LIBS}
    )
    if(MSVC)
        target_compile_options(_native PRIVATE /utf-8 /bigobj /W3)
        target_compile_definitions(_native PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(_native PRIVATE -Wall -Wextra -Wno-unused-parameter)
        set_target_properties(_native PROPERTIES
            BUILD_RPATH "${_MK_RPATH_ORIGIN}:${LLAMA_BIN_DIR}:${CMAKE_CURRENT_BINARY_DIR}"
            INSTALL_RPATH "${_MK_RPATH_ORIGIN}:${LLAMA_BIN_DIR}"
        )
    endif()
    set(_PY_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../memkernel")
    set_target_properties(_native PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${_PY_OUT_DIR}"
        LIBRARY_OUTPUT_DIRECTORY_RELEASE "${_PY_OUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${_PY_OUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${_PY_OUT_DIR}"
    )
endif()
