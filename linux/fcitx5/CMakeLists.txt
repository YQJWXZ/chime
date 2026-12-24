cmake_minimum_required(VERSION 3.20)
project(chime-fcitx5 LANGUAGES CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Fcitx5Core 5.1.7 REQUIRED)
find_package(Threads REQUIRED)
find_program(CARGO_EXECUTABLE cargo REQUIRED)

set(CHIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(CHIME_FFI_TARGET_DIR "${CHIME_ROOT}/target" CACHE PATH
    "Cargo target directory used for the chime-ffi static library")
set(CHIME_FFI_STATIC_LIB "${CHIME_FFI_TARGET_DIR}/release/libchime_ffi.a" CACHE FILEPATH
    "Path to the chime-ffi static library (built without default Apple features)")
set(CHIME_VOICE_WORKER_BIN "${CHIME_FFI_TARGET_DIR}/release/chime-voice-worker")
set(CHIME_REWRITE_WORKER_BIN "${CHIME_FFI_TARGET_DIR}/release/chime-rewrite-worker")
set(CHIME_WORKER_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/fcitx5/chime" CACHE STRING
    "Install directory for the shared voice/rewrite worker binaries (Fcitx5)")
option(CHIME_ENABLE_NEURAL_CPU
    "Build the optional pure-Rust CPU neural reranker into the Linux frontend" ON)
set(CHIME_FFI_FEATURES rewrite-cpu,voice-cpu)
if(CHIME_ENABLE_NEURAL_CPU)
    set(CHIME_FFI_FEATURES "${CHIME_FFI_FEATURES},neural-cpu")
endif()
set(CHIME_FFI_CARGO_ARGS --release -p chime-ffi --no-default-features --features ${CHIME_FFI_FEATURES} --lib --bins)

add_custom_target(chime_ffi_cargo
    COMMAND ${CMAKE_COMMAND} -E env CARGO_TARGET_DIR=${CHIME_FFI_TARGET_DIR}
            ${CARGO_EXECUTABLE} build ${CHIME_FFI_CARGO_ARGS}
    WORKING_DIRECTORY "${CHIME_ROOT}"
    COMMENT "Building chime-ffi library and worker binaries (portable Rust, optional CPU reranker, no Apple Metal)"
    BYPRODUCTS "${CHIME_FFI_STATIC_LIB}" "${CHIME_VOICE_WORKER_BIN}" "${CHIME_REWRITE_WORKER_BIN}"
    VERBATIM)

add_library(chime_ffi STATIC IMPORTED GLOBAL)
set_target_properties(chime_ffi PROPERTIES
    IMPORTED_LOCATION "${CHIME_FFI_STATIC_LIB}"
    INTERFACE_LINK_LIBRARIES "Threads::Threads;${CMAKE_DL_LIBS};m")

# Fcitx5 addon module: libchime-fcitx5.so
add_library(chime-fcitx5 MODULE
    src/chime_addon.cpp
    "${CHIME_ROOT}/linux/common/src/chime_bridge.cpp"
    "${CHIME_ROOT}/linux/common/src/chime_voice_host.cpp"
    "${CHIME_ROOT}/linux/common/src/json.cpp")
add_dependencies(chime-fcitx5 chime_ffi_cargo)
target_include_directories(chime-fcitx5 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CHIME_ROOT}/linux/common/src"
    "${CHIME_ROOT}/crates/ffi/include")
target_link_libraries(chime-fcitx5 PRIVATE
    Fcitx5::Core
    Threads::Threads
    chime_ffi)
target_compile_options(chime-fcitx5 PRIVATE -Wall -Wextra)
set(CHIME_DEFAULT_RESOURCES_DIR "${CMAKE_INSTALL_PREFIX}/share/chime")
set(CHIME_VOICE_WORKER_INSTALL_PATH
    "${CMAKE_INSTALL_PREFIX}/${CHIME_WORKER_INSTALL_DIR}/chime-voice-worker")
set(CHIME_REWRITE_WORKER_INSTALL_PATH
    "${CMAKE_INSTALL_PREFIX}/${CHIME_WORKER_INSTALL_DIR}/chime-rewrite-worker")
target_compile_definitions(chime-fcitx5 PRIVATE
    CHIME_DEFAULT_RESOURCES_DIR="${CHIME_DEFAULT_RESOURCES_DIR}"
    CHIME_VOICE_WORKER_PATH="${CHIME_VOICE_WORKER_INSTALL_PATH}"
    CHIME_REWRITE_WORKER_PATH="${CHIME_REWRITE_WORKER_INSTALL_PATH}")
set_target_properties(chime-fcitx5 PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "chime-fcitx5")
message(STATUS "Chime: building against Fcitx5Core ${Fcitx5Core_VERSION}")
# Compatibility shims for distro Fcitx5 versions older than the Arch package used in development.
if(Fcitx5Core_VERSION VERSION_GREATER_EQUAL 5.1.9)
    target_compile_definitions(chime-fcitx5 PRIVATE
        CHIME_FCITX5_HAS_EVENT_DISPATCHER=1
        CHIME_FCITX5_HAS_SET_CURSOR_INDEX=1)
endif()
if(Fcitx5Core_VERSION VERSION_GREATER_EQUAL 5.1.11)
    target_compile_definitions(chime-fcitx5 PRIVATE CHIME_FCITX5_HAS_CUSTOM_IM_INFO=1)
endif()

# Headless bridge/unit tests (no Fcitx5 or display server required).
enable_testing()
add_executable(chime_bridge_test
    tests/chime_bridge_test.cpp
    "${CHIME_ROOT}/linux/common/src/chime_bridge.cpp"
    "${CHIME_ROOT}/linux/common/src/chime_voice_host.cpp"
    "${CHIME_ROOT}/linux/common/src/json.cpp")
add_dependencies(chime_bridge_test chime_ffi_cargo)
target_include_directories(chime_bridge_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CHIME_ROOT}/linux/common/src"
    "${CHIME_ROOT}/crates/ffi/include")
target_link_libraries(chime_bridge_test PRIVATE Threads::Threads chime_ffi)
target_compile_options(chime_bridge_test PRIVATE -Wall -Wextra)
add_test(NAME chime_bridge_test COMMAND chime_bridge_test)

install(TARGETS chime-fcitx5 LIBRARY DESTINATION "${FCITX_INSTALL_ADDONDIR}")
install(PROGRAMS "${CHIME_VOICE_WORKER_BIN}" "${CHIME_REWRITE_WORKER_BIN}"
        DESTINATION "${CHIME_WORKER_INSTALL_DIR}")
install(FILES data/chime.conf DESTINATION "${FCITX_INSTALL_PKGDATADIR}/addon")
install(FILES data/chime-inputmethod.conf
        DESTINATION "${FCITX_INSTALL_PKGDATADIR}/inputmethod"
        RENAME chime.conf)
# Optional full Chinese lexicon (see docs/linux-fcitx5.md). Without it the engine falls back to
# the tiny built-in unit-test seed and candidate quality is poor.
install(FILES "${CHIME_ROOT}/dist/core.imedict"
        DESTINATION "share/chime"
        OPTIONAL)
