cmake_minimum_required(VERSION 3.5...3.16)

# Standalone: cmake -S plugins/deept_plugin_ppocr -B build/ppocr_plugin && cmake --build build/ppocr_plugin
# In-tree: host ImageProcess already builds shared ncnn; do NOT add LiteOCR's bundled ncnn.
project(deept_plugin_ppocr LANGUAGES CXX)

set(LITEOCR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/LiteOCR"
    CACHE PATH "LiteOCR source directory")

if(NOT EXISTS "${LITEOCR_DIR}/include/liteocr.h")
  message(FATAL_ERROR
    "LiteOCR is missing under the plugin. "
    "Clone with: git clone --recursive https://github.com/futz12/LiteOCR.git "
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/LiteOCR")
endif()

set(LITEOCR_SOURCES
    ${LITEOCR_DIR}/src/backend/liteocr_docinfer.cpp
    ${LITEOCR_DIR}/src/backend/liteocr_uvdoc.cpp
    ${LITEOCR_DIR}/src/backend/liteocr_paddleocrv5.cpp
    ${LITEOCR_DIR}/src/contours/liteocr_findcontours.cpp
    ${LITEOCR_DIR}/src/contours/liteocr_contourutils.cpp
    ${LITEOCR_DIR}/src/liteocr_image.cpp
    ${LITEOCR_DIR}/src/liteocr_imgproc.cpp
    ${LITEOCR_DIR}/src/liteocr_engine.cpp
    ${LITEOCR_DIR}/src/liteocr_c_api.cpp
    ${LITEOCR_DIR}/src/clipper.cpp
)

# Newer LiteOCR C API versions also expose the LaTeX OCR backend.
# Keep compatibility with standalone checkouts that predate that backend.
if(EXISTS "${LITEOCR_DIR}/src/backend/liteocr_latexocr.cpp")
  list(APPEND LITEOCR_SOURCES
       "${LITEOCR_DIR}/src/backend/liteocr_latexocr.cpp")
endif()

# Host (DeepT) already created shared `ncnn`. Reuse it — adding LiteOCR's
# submodule ncnn duplicates glslang/SPIRV/ncnn targets (CMP0002).
if(TARGET ncnn)
  message(STATUS "deept_plugin_ppocr: linking against host ncnn")
  add_library(LiteOCR STATIC ${LITEOCR_SOURCES})
  set_target_properties(LiteOCR PROPERTIES
      POSITION_INDEPENDENT_CODE ON
      CXX_STANDARD 11
      CXX_STANDARD_REQUIRED ON
  )
  target_include_directories(LiteOCR
      PUBLIC
          $<BUILD_INTERFACE:${LITEOCR_DIR}/include>
      PRIVATE
          ${LITEOCR_DIR}/src
  )
  target_link_libraries(LiteOCR PUBLIC ncnn)
  if(WIN32)
    target_compile_definitions(LiteOCR PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  endif()
else()
  # Standalone plugin build: use LiteOCR's own CMake (bundled ncnn).
  if(NOT EXISTS "${LITEOCR_DIR}/ncnn/CMakeLists.txt")
    message(FATAL_ERROR
      "LiteOCR's ncnn submodule is missing. "
      "Run: git -C \"${LITEOCR_DIR}\" submodule update --init --recursive")
  endif()
  set(LITEOCR_BUILD_SHARED OFF CACHE BOOL "" FORCE)
  set(LITEOCR_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  set(NCNN_SHARED_LIB ON CACHE BOOL "" FORCE)
  set(NCNN_VULKAN ON CACHE BOOL "" FORCE)
  add_subdirectory(${LITEOCR_DIR} ${CMAKE_CURRENT_BINARY_DIR}/LiteOCR
                   EXCLUDE_FROM_ALL)
endif()

set(PPOCR_PLUGIN_SOURCES
    ppocr_plugin.cpp
    ppocr_engine.cpp
    paddleocr_vl_engine.cpp
)

add_library(deept_plugin_ppocr SHARED ${PPOCR_PLUGIN_SOURCES})

target_include_directories(deept_plugin_ppocr PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LITEOCR_DIR}/include
)

target_link_libraries(deept_plugin_ppocr PRIVATE
    LiteOCR
    ncnn
)

target_compile_definitions(deept_plugin_ppocr PRIVATE
    _CRT_SECURE_NO_WARNINGS
    UNICODE
    _UNICODE
)

if(MINGW)
  target_compile_options(deept_plugin_ppocr PRIVATE -static-libgcc -static-libstdc++)
  target_link_options(deept_plugin_ppocr PRIVATE
      -static-libgcc -static-libstdc++ -Wl,-Bstatic -lpthread -Wl,-Bdynamic)
endif()

set(_deept_plugin_out "${CMAKE_BINARY_DIR}/bin/plugins")
set_target_properties(deept_plugin_ppocr PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY "${_deept_plugin_out}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${_deept_plugin_out}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${_deept_plugin_out}"
    LIBRARY_OUTPUT_DIRECTORY "${_deept_plugin_out}"
    LIBRARY_OUTPUT_DIRECTORY_DEBUG "${_deept_plugin_out}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${_deept_plugin_out}"
)

# Copy LiteOCR models next to the plugin so the default model search path
# (<plugin_dir>/models) works out of the box.
set(PPOCR_MODELS_SOURCE_DIR "${LITEOCR_DIR}/models")
set(PPOCR_MODELS_DEST_DIR "${CMAKE_BINARY_DIR}/bin/plugins/models")

set(PADDLEOCR_VL_MODEL_DIR "" CACHE PATH
    "PaddleOCR-VL-1.8 ncnn model directory")

if(EXISTS "${PPOCR_MODELS_SOURCE_DIR}")
  file(GLOB PPOCR_MODEL_FILES CONFIGURE_DEPENDS
       "${PPOCR_MODELS_SOURCE_DIR}/*")
  if(PPOCR_MODEL_FILES)
    file(COPY ${PPOCR_MODEL_FILES} DESTINATION "${PPOCR_MODELS_DEST_DIR}")
    message(STATUS "Copied LiteOCR models to ${PPOCR_MODELS_DEST_DIR}")
  endif()
endif()

if(PADDLEOCR_VL_MODEL_DIR AND EXISTS "${PADDLEOCR_VL_MODEL_DIR}/vision.ncnn.param")
  set(PADDLEOCR_VL_MODELS_DEST_DIR
      "${CMAKE_BINARY_DIR}/bin/plugins/models/paddleocr-vl-1.8")
  file(GLOB PADDLEOCR_VL_MODEL_FILES CONFIGURE_DEPENDS
       "${PADDLEOCR_VL_MODEL_DIR}/*")
  file(COPY ${PADDLEOCR_VL_MODEL_FILES}
       DESTINATION "${PADDLEOCR_VL_MODELS_DEST_DIR}")
  message(STATUS "Copied PaddleOCR-VL-1.8 models to ${PADDLEOCR_VL_MODELS_DEST_DIR}")
endif()
