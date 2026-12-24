# Recorded slices of real games' threads (slice_recorder.h, slice_replay.c): maintainer tools, in no product.
if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android)$")
  add_library(x86port_slice_recorder STATIC slice_recorder.c slice_cpu.c)
  target_include_directories(x86port_slice_recorder PUBLIC .)
  target_link_libraries(x86port_slice_recorder PUBLIC x86port_runtime)
  x86p_strict_target(x86port_slice_recorder)
endif()
# The replay's interpreter is this project's own test oracle.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR AND NOT WIN32 AND NOT EMSCRIPTEN)
  add_executable(slice_replay slice_replay.c slice_cpu.c)
  target_link_libraries(slice_replay PRIVATE x86port_runtime x86port_test_oracle)
  x86p_strict_target(slice_replay)
endif()
