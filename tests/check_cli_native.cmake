# A native stream from the cuda provider plays without naming its numerics, although the directory means nvcr.fx.v1.
set(input "${TEST_DIRECTORY}/native-input-${CODEC}.yuv")
set(stream "${TEST_DIRECTORY}/native-${CODEC}.nvcr")
set(output "${TEST_DIRECTORY}/native-output-${CODEC}.yuv")
string(REPEAT "0123456789abcdef" 7128 pictures)  # three of 176x144
file(WRITE "${input}" "${pictures}")
file(REMOVE "${stream}" "${output}")
foreach(arguments
        "encode;-i;${input};-o;${stream};-s;176x144;--numerics;native"
        "decode;-i;${stream};-o;${output}")
    execute_process(
        COMMAND "${NVCR_CLI}" ${arguments} --codec "${CODEC}" --engine-dir "${BUNDLE}"
        RESULT_VARIABLE result OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "nvcr ${arguments}: ${stdout}${stderr}")
    endif()
endforeach()
file(SIZE "${output}" bytes)
if(NOT bytes EQUAL 114048)
    message(FATAL_ERROR "decoded ${bytes} bytes instead of 114048")
endif()
