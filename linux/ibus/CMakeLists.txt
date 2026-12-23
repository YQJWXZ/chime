cmake_minimum_required(VERSION 3.20)
project(chime-ibus LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(GNUInstallDirs)
find_package(PkgConfig REQUIRED)
pkg_check_modules(IBUS REQUIRED IMPORTED_TARGET ibus-1.0)
find_package(Threads REQUIRED)
find_program(CARGO_EXECUTABLE cargo REQUIRED)

set(CHIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(CHIME_FFI_TARGET_DIR "${CHIME_ROOT}/target" CACHE PATH
    "Cargo target directory used for the chime-ffi static library")
set(CHIME_FFI_STATIC_LIB "${CHIME_FFI_TARGET_DIR}/release/libchime_ffi.a" CACHE FILEPATH
    "Path to the chime-ffi static library (built without default Apple features)")
set(CHIME_IBUS_ENGINE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/ibus" CACHE STRING
    "Install directory for the IBus engine executable, relative to the install prefix")
option(CHIME_ENABLE_NEURAL_CPU
    "Build the optional pure-Rust CPU neural reranker into the IBus engine" ON)

set(CHIME_FFI_FEATURES rewrite-cpu,voice-cpu)
if(CHIME_ENABLE_NEURAL_CPU)
    set(CHIME_FFI_FEATURES "${CHIME_FFI_FEATURES},neural-cpu")
endif()
set(CHIME_FFI_CARGO_ARGS --release -p chime-ffi --no-default-features --features ${CHIME_FFI_FEATURES})

add_custom_target(chime_ffi_cargo
    COMMAND ${CMAKE_COMMAND} -E env CARGO_TARGET_DIR=${CHIME_FFI_TARGET_DIR}
            ${CARGO_EXECUTABLE} build ${CHIME_FFI_CARGO_ARGS}
    WORKING_DIRECTORY "${CHIME_ROOT}"
    COMMENT "Building chime-ffi static library (portable Rust, optional CPU reranker, no Apple Metal)"
    BYPRODUCTS "${CHIME_FFI_STATIC_LIB}"
    VERBATIM)

add_library(chime_ffi STATIC IMPORTED GLOBAL)
set_target_properties(chime_ffi PROPERTIES
    IMPORTED_LOCATION "${CHIME_FFI_STATIC_LIB}"
    INTERFACE_LINK_LIBRARIES "Threads::Threads;${CMAKE_DL_LIBS};m")

set(CHIME_IBUS_ENGINE_PATH
    "${CMAKE_INSTALL_PREFIX}/${CHIME_IBUS_ENGINE_INSTALL_DIR}/chime-ibus-engine")

configure_file(data/chime.xml.in "${CMAKE_CURRENT_BINARY_DIR}/chime.xml" @ONLY)

add_executable(chime-ibus-engine
    src/chime_ibus_engine.cpp
    src/chime_ibus_keymap.cpp
    src/chime_ibus_main.cpp
    "${CHIME_ROOT}/linux/common/src/chime_bridge.cpp"
    "${CHIME_ROOT}/linux/common/src/json.cpp")
add_dependencies(chime-ibus-engine chime_ffi_cargo)
target_include_directories(chime-ibus-engine PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CHIME_ROOT}/linux/common/src"
    "${CHIME_ROOT}/crates/ffi/include")
target_link_libraries(chime-ibus-engine PRIVATE
    PkgConfig::IBUS
    chime_ffi)
target_compile_options(chime-ibus-engine PRIVATE -Wall -Wextra)
set(CHIME_DEFAULT_RESOURCES_DIR "${CMAKE_INSTALL_PREFIX}/share/chime")
target_compile_definitions(chime-ibus-engine PRIVATE
    CHIME_DEFAULT_RESOURCES_DIR="${CHIME_DEFAULT_RESOURCES_DIR}")

enable_testing()
add_executable(chime_ibus_test
    tests/chime_ibus_test.cpp
    src/chime_ibus_keymap.cpp
    "${CHIME_ROOT}/linux/common/src/chime_bridge.cpp"
    "${CHIME_ROOT}/linux/common/src/json.cpp")
add_dependencies(chime_ibus_test chime_ffi_cargo)
target_include_directories(chime_ibus_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CHIME_ROOT}/linux/common/src"
    "${CHIME_ROOT}/crates/ffi/include")
target_link_libraries(chime_ibus_test PRIVATE PkgConfig::IBUS chime_ffi)
target_compile_options(chime_ibus_test PRIVATE -Wall -Wextra)
add_test(NAME chime_ibus_test COMMAND chime_ibus_test)

install(TARGETS chime-ibus-engine RUNTIME DESTINATION "${CHIME_IBUS_ENGINE_INSTALL_DIR}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/chime.xml"
        DESTINATION "share/ibus/component")
install(FILES "${CHIME_ROOT}/dist/core.imedict"
        DESTINATION "share/chime"
        OPTIONAL)
