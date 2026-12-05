cmake_minimum_required(VERSION 3.24)
project(ember VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

function(ember_test name library)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE ${library})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

add_library(ember_backend src/cpu_backend.cpp)
target_include_directories(ember_backend PUBLIC include)

if(BUILD_TESTING)
    ember_test(backend_test ember_backend)
endif()

add_library(ember_tokenizer src/tokenizer.cpp)
target_include_directories(ember_tokenizer PUBLIC include)

if(BUILD_TESTING)
    ember_test(tokenizer_test ember_tokenizer)
endif()
