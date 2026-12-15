cmake_minimum_required(VERSION 3.16)
project(person_detect C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(DETECT_BUILD_APP "Build the ncnn application (needs ncnn)" ON)
option(DETECT_STRICT_WARNINGS "Enable strict warning set" ON)

# ---------------------------------------------------------------------------
# detcore: pure C11 pipeline core (image, decode, motion, tracker).
# No ncnn, no OpenCV, no malloc - this is the MISRANow-style part.
# ---------------------------------------------------------------------------
add_library(detcore STATIC
  src/image.c
  src/nanodet_decode.c
  src/yolo26_decode.c
  src/motion.c
  src/tracker.c
)
target_include_directories(detcore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
find_library(MATH_LIBRARY m)
if(MATH_LIBRARY)
  target_link_libraries(detcore PUBLIC ${MATH_LIBRARY})
endif()

if(DETECT_STRICT_WARNINGS)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(detcore PRIVATE
      -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
      -Wstrict-prototypes -Wmissing-prototypes -Wold-style-definition
      -Wfloat-equal)
  endif()
endif()

enable_testing()
add_executable(test_core tests/test_core.c src/ppm_io.c)
target_link_libraries(test_core PRIVATE detcore)
add_test(NAME test_core COMMAND test_core)

# ---------------------------------------------------------------------------
# Application: main + ncnn (via its C API) wrapper.
# ---------------------------------------------------------------------------
if(DETECT_BUILD_APP)
  find_package(ncnn QUIET)
  if(NOT ncnn_FOUND)
    # Allow pointing at a staged install:  -Dncnn_DIR=/opt/ncnn/lib/cmake/ncnn
    message(WARNING
      "ncnn not found (set -Dncnn_DIR=<ncnn install>/lib/cmake/ncnn). "
      "Building core + tests only; the application needs ncnn with "
      "-DNCNN_C_API=ON. See README.")
    set(DETECT_BUILD_APP OFF)
  endif()
endif()

if(DETECT_BUILD_APP)
  add_executable(person_detect src/main.c src/nanodet_ncnn.c src/ppm_io.c)
  if(TARGET ncnn)
    target_link_libraries(person_detect PRIVATE detcore ncnn)
  else()
    target_link_libraries(person_detect PRIVATE detcore ncnn)
  endif()
  if(DETECT_STRICT_WARNINGS AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(person_detect PRIVATE
      -Wall -Wextra -Wpedantic -Wshadow -Wstrict-prototypes
      -Wmissing-prototypes -Wold-style-definition)
  endif()
  # Threads: ncnn itself uses OpenMP/pthreads internally.
  find_package(Threads REQUIRED)
  target_link_libraries(person_detect PRIVATE Threads::Threads)
  install(TARGETS person_detect RUNTIME DESTINATION bin)

  # REST server (person_rest): POSIX sockets + camera capture placeholder
  # + detector, serving a video stream and JSON API for a phone web app.
  # POSIX-only, so skip it in Windows builds.
  if(NOT WIN32)
    add_executable(person_rest
      src/main_rest.c src/rest_server.c src/cam.c
      src/nanodet_ncnn.c src/ppm_io.c)
    target_link_libraries(person_rest PRIVATE detcore ncnn Threads::Threads)
    if(DETECT_STRICT_WARNINGS AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(person_rest PRIVATE
        -Wall -Wextra -Wpedantic -Wshadow -Wstrict-prototypes
        -Wmissing-prototypes -Wold-style-definition)
    endif()
    install(TARGETS person_rest RUNTIME DESTINATION bin)
  endif()
endif()
