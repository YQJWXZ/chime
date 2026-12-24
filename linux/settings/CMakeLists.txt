cmake_minimum_required(VERSION 3.20)
project(chime-settings LANGUAGES CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(GTK4 REQUIRED IMPORTED_TARGET gtk4)
pkg_check_modules(ADWAITA REQUIRED IMPORTED_TARGET libadwaita-1)
pkg_check_modules(SOUP3 REQUIRED IMPORTED_TARGET libsoup-3.0)
find_package(Threads REQUIRED)
find_program(CARGO_EXECUTABLE cargo REQUIRED)

set(CHIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(CHIME_FFI_TARGET_DIR "${CHIME_ROOT}/target" CACHE PATH
    "Cargo target directory used for the chime-ffi static library")
set(CHIME_FFI_STATIC_LIB "${CHIME_FFI_TARGET_DIR}/release/libchime_ffi.a" CACHE FILEPATH
    "Path to the chime-ffi static library (built without default Apple features)")
option(CHIME_ENABLE_NEURAL_CPU
    "Build the optional pure-Rust CPU neural reranker into the settings app" ON)

set(CHIME_FFI_FEATURES rewrite-cpu,voice-cpu)
if(CHIME_ENABLE_NEURAL_CPU)
    set(CHIME_FFI_FEATURES "${CHIME_FFI_FEATURES},neural-cpu")
endif()
set(CHIME_FFI_CARGO_ARGS --release -p chime-ffi --no-default-features --features ${CHIME_FFI_FEATURES} --lib --bins)

add_custom_target(chime_settings_ffi_cargo
    COMMAND ${CMAKE_COMMAND} -E env CARGO_TARGET_DIR=${CHIME_FFI_TARGET_DIR}
            ${CARGO_EXECUTABLE} build ${CHIME_FFI_CARGO_ARGS}
    WORKING_DIRECTORY "${CHIME_ROOT}"
    COMMENT "Building chime-ffi library (portable Rust, optional CPU reranker, no Apple Metal)"
    BYPRODUCTS "${CHIME_FFI_STATIC_LIB}"
    VERBATIM)

add_library(chime_ffi STATIC IMPORTED GLOBAL)
set_target_properties(chime_ffi PROPERTIES
    IMPORTED_LOCATION "${CHIME_FFI_STATIC_LIB}"
    INTERFACE_LINK_LIBRARIES "Threads::Threads;${CMAKE_DL_LIBS};m")

add_executable(chime-settings
    src/main.cpp
    "${CHIME_ROOT}/linux/common/src/json.cpp"
    src/i18n.cpp
    src/model_status.cpp
    src/download.cpp)
add_dependencies(chime-settings chime_settings_ffi_cargo)
target_include_directories(chime-settings PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CHIME_ROOT}/linux/common/src"
    "${CHIME_ROOT}/crates/ffi/include")
target_link_libraries(chime-settings PRIVATE
    PkgConfig::GTK4
    PkgConfig::ADWAITA
    PkgConfig::SOUP3
    Threads::Threads
    chime_ffi)
target_compile_options(chime-settings PRIVATE -Wall -Wextra)

enable_testing()
add_executable(chime-settings-test
    tests/settings_test.cpp
    "${CHIME_ROOT}/linux/common/src/json.cpp"
    src/i18n.cpp
    src/model_status.cpp
    src/download.cpp)
target_include_directories(chime-settings-test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CHIME_ROOT}/linux/common/src")
target_link_libraries(chime-settings-test PRIVATE
    PkgConfig::SOUP3
    Threads::Threads)
target_compile_options(chime-settings-test PRIVATE -Wall -Wextra)
add_test(NAME chime_settings_test COMMAND chime-settings-test)

install(TARGETS chime-settings RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(FILES data/app.tyrchen.chime.Settings.desktop
        DESTINATION "${CMAKE_INSTALL_DATADIR}/applications")
if(EXISTS "${CHIME_ROOT}/ios/ChimeApp/Assets.xcassets/AppIcon.appiconset/AppIcon.png")
    install(FILES "${CHIME_ROOT}/ios/ChimeApp/Assets.xcassets/AppIcon.appiconset/AppIcon.png"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/pixmaps"
            RENAME chime.png)
endif()
