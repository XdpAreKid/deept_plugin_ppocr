cmake_minimum_required(VERSION 3.5...3.16)

# PPOCR Plugin DLL — exports DeepT_QueryPluginV1 / DeepT_CreateOcrApiV1.
# Wraps LiteOCR (third_party/LiteOCR) for on-device PaddleOCR inference.

set(LITEOCR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/LiteOCR"
    CACHE PATH "LiteOCR source directory")

# Ensure the LiteOCR ncnn submodule is present.
if(NOT EXISTS "${LITEOCR_DIR}/ncnn/CMakeLists.txt")
  message(FATAL_ERROR
    "LiteOCR's ncnn submodule is missing. "
    "Please run: git submodule update --init --recursive third_party/LiteOCR/ncnn")
endif()

# Configure LiteOCR build options before adding its subdirectory.
set(LITEOCR_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(LITEOCR_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

# Build LiteOCR as a static library dependency. EXCLUDE_FROM_ALL keeps its
# examples/tests from being built by default.
add_subdirectory(${LITEOCR_DIR} ${CMAKE_CURRENT_BINARY_DIR}/LiteOCR
                 EXCLUDE_FROM_ALL)

set(PPOCR_PLUGIN_SOURCES
    ppocr_plugin.cpp
    ppocr_engine.cpp
)

add_library(deept_plugin_ppocr SHARED ${PPOCR_PLUGIN_SOURCES})

target_include_directories(deept_plugin_ppocr PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LITEOCR_DIR}/include
)

target_link_libraries(deept_plugin_ppocr PRIVATE
    LiteOCR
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

set_target_properties(deept_plugin_ppocr PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/plugins"
)

# Copy LiteOCR models next to the plugin so the default model search path
# (<plugin_dir>/models) works out of the box.
set(PPOCR_MODELS_SOURCE_DIR "${LITEOCR_DIR}/models")
set(PPOCR_MODELS_DEST_DIR "${CMAKE_BINARY_DIR}/bin/plugins/models")

if(EXISTS "${PPOCR_MODELS_SOURCE_DIR}")
  file(GLOB PPOCR_MODEL_FILES CONFIGURE_DEPENDS
       "${PPOCR_MODELS_SOURCE_DIR}/*")
  if(PPOCR_MODEL_FILES)
    file(COPY ${PPOCR_MODEL_FILES} DESTINATION "${PPOCR_MODELS_DEST_DIR}")
    message(STATUS "Copied LiteOCR models to ${PPOCR_MODELS_DEST_DIR}")
  endif()
endif()
