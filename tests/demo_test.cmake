execute_process(
    COMMAND "${EXE}" generate "${CHECKPOINT}" "say hello" "${BACKEND}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
)
if(NOT result EQUAL 0 OR NOT output STREQUAL "Hello!\n")
    message(FATAL_ERROR "Generation failed (${result}): ${output}${error}")
endif()
