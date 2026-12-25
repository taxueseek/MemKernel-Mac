cmake_minimum_required(VERSION 3.18)
project(memkernel_cpp LANGUAGES C CXX)

option(MK_BUILD_PYTHON "Build Python nanobind module" ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(_DEFAULT_LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../llama.cpp" ABSOLUTE)
set(LLAMA_CPP_DIR "${_DEFAULT_LLAMA_DIR}" CACHE PATH "Path to local llama.cpp")
set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build-memkernel-mac" CACHE PATH "Path to built llama.cpp")
set(LLAMA_BIN_DIR "${LLAMA_CPP_BUILD_DIR}/bin")

set(_LLAMA_HINTS "${LLAMA_BIN_DIR}" "${LLAMA_CPP_BUILD_DIR}/src" "${LLAMA_CPP_BUILD_DIR}/ggml/src")
find_library(LLAMA_LIB llama PATHS ${_LLAMA_HINTS} NO_DEFAULT_PATH REQUIRED)
find_library(GGML_LIB ggml PATHS ${_LLAMA_HINTS} NO_DEFAULT_PATH REQUIRED)
find_library(GGML_BASE_LIB ggml-base PATHS ${_LLAMA_HINTS} NO_DEFAULT_PATH REQUIRED)
find_package(ZLIB REQUIRED)
find_package(CURL REQUIRED)

set(MK_SYS_LIBS pthread ZLIB::ZLIB CURL::libcurl)
if(APPLE)
    list(APPEND MK_SYS_LIBS "-framework Accelerate")
    set(_MK_RPATH "@loader_path:${LLAMA_BIN_DIR}")
else()
    list(APPEND MK_SYS_LIBS dl)
    set(_MK_RPATH "$ORIGIN:${LLAMA_BIN_DIR}")
endif()

set(MK_CORE_SOURCES
    src/mk_llama.cpp
    src/mk_text.cpp
    src/mk_npz.cpp
    src/mk_store.cpp
    src/mk_llm.cpp
    src/mk_ops.cpp
    src/mk_session.cpp
    "${LLAMA_CPP_DIR}/vendor/hash/sha256/sha256.c"
    "${LLAMA_CPP_DIR}/src/unicode.cpp"
    "${LLAMA_CPP_DIR}/src/unicode-data.cpp"
)

add_library(memkernel_core OBJECT ${MK_CORE_SOURCES})
target_include_directories(memkernel_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)
target_include_directories(memkernel_core PRIVATE
    "${LLAMA_CPP_DIR}/src"
    "${LLAMA_CPP_DIR}/vendor"
    "${LLAMA_CPP_DIR}/vendor/hash"
)
target_compile_options(memkernel_core PRIVATE -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter)
set_source_files_properties(
    "${LLAMA_CPP_DIR}/vendor/hash/sha256/sha256.c"
    "${LLAMA_CPP_DIR}/src/unicode.cpp"
    "${LLAMA_CPP_DIR}/src/unicode-data.cpp"
    PROPERTIES COMPILE_OPTIONS "-O3;-w"
)

add_library(memkernel SHARED src/mk_capi.cpp $<TARGET_OBJECTS:memkernel_core>)
target_compile_definitions(memkernel PRIVATE MK_BUILDING_DLL)
target_include_directories(memkernel PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/../include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
)
target_include_directories(memkernel PRIVATE "${LLAMA_CPP_DIR}/vendor")
target_link_libraries(memkernel PUBLIC "${LLAMA_LIB}" "${GGML_LIB}" "${GGML_BASE_LIB}" ${MK_SYS_LIBS})
target_compile_options(memkernel PRIVATE -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter)
set_target_properties(memkernel PROPERTIES
    BUILD_RPATH "${_MK_RPATH}"
    INSTALL_RPATH "${_MK_RPATH}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

add_executable(test_capi tests/test_capi.c)
target_link_libraries(test_capi PRIVATE memkernel pthread m)
target_compile_options(test_capi PRIVATE -Wall -Wextra -Werror -Wpedantic)
set_target_properties(test_capi PROPERTIES
    BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}:${LLAMA_BIN_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

get_filename_component(_MK_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(_MK_DEFAULT_PY "${_MK_REPO_ROOT}/../.venv/bin/python")
set(_MK_DEFAULT_DAEMON "${_MK_REPO_ROOT}/scripts/mcp_daemon.py")
add_executable(memkernel-mcp src/mk_mcp_shim.c)
target_compile_definitions(memkernel-mcp PRIVATE
    MK_DEFAULT_DAEMON_PYTHON="${_MK_DEFAULT_PY}"
    MK_DEFAULT_DAEMON_SCRIPT="${_MK_DEFAULT_DAEMON}"
)
target_compile_options(memkernel-mcp PRIVATE -O3 -Wall -Wextra -Werror -Wpedantic)
set_target_properties(memkernel-mcp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
)

if(MK_BUILD_PYTHON)
    find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR RESULT_VARIABLE NB_RC
    )
    if(NOT NB_RC EQUAL 0)
        message(FATAL_ERROR "nanobind not found for ${Python_EXECUTABLE}")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
    find_package(nanobind CONFIG REQUIRED)

    nanobind_add_module(_native bindings/py_memkernel.cpp $<TARGET_OBJECTS:memkernel_core>)
    target_include_directories(_native PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../include"
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${LLAMA_CPP_DIR}/include"
        "${LLAMA_CPP_DIR}/ggml/include"
        "${LLAMA_CPP_DIR}/vendor"
    )
    target_link_libraries(_native PRIVATE "${LLAMA_LIB}" "${GGML_LIB}" "${GGML_BASE_LIB}" ${MK_SYS_LIBS})
    target_compile_options(_native PRIVATE -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter)
    set(_PY_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../memkernel")
    set_target_properties(_native PROPERTIES
        BUILD_RPATH "${_MK_RPATH}:${CMAKE_CURRENT_BINARY_DIR}"
        INSTALL_RPATH "${_MK_RPATH}"
        LIBRARY_OUTPUT_DIRECTORY "${_PY_OUT_DIR}"
    )
endif()
