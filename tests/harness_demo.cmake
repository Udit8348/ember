function(check_conversation prompt expected_answer expected_trace)
    execute_process(
        COMMAND "${EXE}" run "${CHECKPOINT}" "${prompt}" "${BACKEND}"
        RESULT_VARIABLE result
        OUTPUT_VARIABLE answer
        ERROR_VARIABLE trace
        TIMEOUT 15
    )
    if(NOT result EQUAL 0 OR NOT answer STREQUAL "${expected_answer}\n" OR
       NOT trace STREQUAL "${expected_trace}")
        message(FATAL_ERROR "Conversation failed for '${prompt}' (${result}): ${answer}${trace}")
    endif()
endfunction()

check_conversation("add 2 and 3" "The sum is 5." "tool add {\"a\":2,\"b\":3} -> 5\n")
check_conversation("add 7 and 4" "The sum is 11." "tool add {\"a\":7,\"b\":4} -> 11\n")
check_conversation("add 1 and 8" "The sum is 9." "tool add {\"a\":1,\"b\":8} -> 9\n")
check_conversation("add 6 and 6" "The sum is 12." "tool add {\"a\":6,\"b\":6} -> 12\n")
check_conversation("say hello" "Hello!" "")
