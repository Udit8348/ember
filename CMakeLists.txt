cmake_minimum_required(VERSION 3.24)
project(ember VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

function(ember_test name library)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE ${library})
    add_test(NAME ${name} COMMAND ${name} ${ARGN})
endfunction()

add_library(ember_backend src/cpu_backend.cpp)
target_include_directories(ember_backend PUBLIC include)

option(EMBER_ENABLE_METAL "Build the Apple Metal backend" ${APPLE})
if(EMBER_ENABLE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "The Metal backend requires macOS")
    endif()
    enable_language(OBJCXX)
    set_target_properties(ember_backend PROPERTIES
        OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED YES OBJCXX_EXTENSIONS NO)
    target_sources(ember_backend PRIVATE src/metal_backend.mm)
    target_compile_options(ember_backend PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    target_compile_definitions(ember_backend PUBLIC EMBER_HAS_METAL=1)
    target_link_libraries(ember_backend PRIVATE "-framework Metal" "-framework Foundation")
endif()

if(BUILD_TESTING)
    ember_test(backend_test ember_backend)
    if(EMBER_ENABLE_METAL)
        ember_test(metal_test ember_backend)
        set_tests_properties(metal_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

add_library(ember_tokenizer src/tokenizer.cpp)
target_include_directories(ember_tokenizer PUBLIC include)

if(BUILD_TESTING)
    ember_test(tokenizer_test ember_tokenizer)
endif()

add_library(ember_model src/model.cpp)
target_link_libraries(ember_model PUBLIC ember_backend)

if(BUILD_TESTING)
    ember_test(model_test ember_model)
endif()

add_library(ember_generation src/generator.cpp)
target_link_libraries(ember_generation PUBLIC ember_model ember_tokenizer)

add_executable(ember app/main.cpp)
target_link_libraries(ember PRIVATE ember_generation)

if(BUILD_TESTING)
    ember_test(generation_retry_test ember_generation "${PROJECT_SOURCE_DIR}/examples/demo.ember")
    add_test(NAME generation_demo COMMAND ${CMAKE_COMMAND}
        "-DEXE=$<TARGET_FILE:ember>"
        "-DCHECKPOINT=${PROJECT_SOURCE_DIR}/examples/demo.ember"
        "-DBACKEND=cpu"
        -P "${PROJECT_SOURCE_DIR}/tests/demo_test.cmake")
endif()

add_library(ember_mcp src/mcp.cpp src/mcp_process.cpp)
target_include_directories(ember_mcp PUBLIC include)
target_include_directories(ember_mcp SYSTEM PUBLIC third_party)

target_sources(ember PRIVATE app/tools.cpp)

if(BUILD_TESTING)
    ember_test(mcp_test ember_mcp)
endif()

add_library(ember_harness src/harness.cpp)
target_link_libraries(ember_harness PUBLIC ember_mcp)
target_link_libraries(ember PRIVATE ember_harness)

if(BUILD_TESTING)
    ember_test(harness_test ember_harness)
    add_test(NAME harness_demo COMMAND ${CMAKE_COMMAND}
        "-DEXE=$<TARGET_FILE:ember>"
        "-DCHECKPOINT=${PROJECT_SOURCE_DIR}/examples/demo.ember"
        "-DBACKEND=cpu"
        -P "${PROJECT_SOURCE_DIR}/tests/harness_demo.cmake")
endif()

add_library(ember_vector_index src/vector_index.cpp)
target_include_directories(ember_vector_index PUBLIC include)
target_link_libraries(ember PRIVATE ember_vector_index)

if(BUILD_TESTING)
    ember_test(vector_index_test ember_vector_index)
endif()
