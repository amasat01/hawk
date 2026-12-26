# hawk_derive: write the derivative of a C++ kernel into the build tree.
#
#   hawk_derive(TARGET <target> SOURCE <file> KERNEL <qualified name> WRT <a;b>
#               [DIRECTION forward|reverse] [NAME <function>] [OUT <file>] [PYTHON <interpreter>])
#
# Runs `python -m hawk derive` before <target> compiles and writes OUT (default
# ${CMAKE_CURRENT_BINARY_DIR}/<name>.h, <name> being NAME or <kernel>_jvp / <kernel>_vjp with `::` written `_`), then
# adds OUT's folder to <target>'s include path, so the target includes the file by its name. The include directories
# and compile definitions are those of <target>; they reach the command in a response file written when CMake
# generates the build system.
#
# The derivative is regenerated when SOURCE or any project header it includes changes: the library names the files it
# read, and the command writes them as a dependency file (DEPFILE) beside OUT. OUT is rewritten only if its bytes
# differ, so an edit that changes no computation (a comment, the layout) does not rebuild what includes it. The files
# watched are those read from SOURCE's folder and from the include directories of <target>.
# CMake 3.20 or newer: the first version in which DEPFILE is honoured by the Makefile generators.
function(hawk_derive)
  if(CMAKE_VERSION VERSION_LESS 3.20)
    message(FATAL_ERROR "hawk_derive needs CMake 3.20 or newer (DEPFILE on the Makefile generators); this is CMake ${CMAKE_VERSION}")
  endif()
  cmake_parse_arguments(HD "" "TARGET;SOURCE;KERNEL;DIRECTION;NAME;OUT;PYTHON" "WRT" ${ARGN})
  foreach(required TARGET SOURCE KERNEL WRT)
    if(NOT HD_${required})
      message(FATAL_ERROR "hawk_derive: ${required} is required")
    endif()
  endforeach()
  if(NOT HD_DIRECTION)
    set(HD_DIRECTION forward)
  endif()
  if(NOT HD_PYTHON)
    set(HD_PYTHON python3)
  endif()
  if(NOT HD_NAME)
    string(REPLACE "::" "_" HD_NAME "${HD_KERNEL}")
    if(HD_DIRECTION STREQUAL "reverse")
      string(APPEND HD_NAME "_vjp")
    else()
      string(APPEND HD_NAME "_jvp")
    endif()
  endif()
  if(NOT HD_OUT)
    set(HD_OUT "${CMAKE_CURRENT_BINARY_DIR}/${HD_NAME}.h")
  endif()
  get_filename_component(source "${HD_SOURCE}" ABSOLUTE)
  get_filename_component(out_dir "${HD_OUT}" DIRECTORY)
  string(REPLACE ";" "," wrt "${HD_WRT}")

  set(response "${CMAKE_CURRENT_BINARY_DIR}/${HD_NAME}.derive.rsp")
  set(includes "$<TARGET_PROPERTY:${HD_TARGET},INCLUDE_DIRECTORIES>")
  set(defines "$<TARGET_PROPERTY:${HD_TARGET},COMPILE_DEFINITIONS>")
  # One argument per line, and no blank line: a conditional carries its own line break.
  file(GENERATE OUTPUT "${response}" CONTENT
"$<$<BOOL:${includes}>:-I$<JOIN:${includes},\n-I>\n>$<$<BOOL:${defines}>:-D$<JOIN:${defines},\n-D>\n>")

  add_custom_command(
    OUTPUT "${HD_OUT}"
    COMMAND "${HD_PYTHON}" -m hawk derive "${source}" "${HD_KERNEL}" --wrt "${wrt}"
            --direction "${HD_DIRECTION}" --name "${HD_NAME}" "@${response}" -o "${HD_OUT}"
            --depfile "${HD_OUT}.d"
    DEPENDS "${source}" "${response}"
    DEPFILE "${HD_OUT}.d"
    COMMENT "Writing the derivative of ${HD_KERNEL} for ${HD_TARGET}"
    VERBATIM)
  target_sources(${HD_TARGET} PRIVATE "${HD_OUT}")
  target_include_directories(${HD_TARGET} PRIVATE "${out_dir}")
endfunction()
