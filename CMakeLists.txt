cmake_minimum_required(VERSION 3.22)

set(HUATENG_BACKEND "CUDA" CACHE STRING "GPU compute backend: CUDA or HIP")
set_property(CACHE HUATENG_BACKEND PROPERTY STRINGS CUDA HIP)

if(HUATENG_BACKEND STREQUAL "HIP")
    project(HuaTeng VERSION 1.7.2 LANGUAGES CXX)
else()
    project(HuaTeng VERSION 1.7.2 LANGUAGES CXX CUDA)
endif()
add_compile_definitions(HUATENG_VERSION_STR="${PROJECT_VERSION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(HUATENG_ENABLE_AVX512 "Enable AVX-512 CPU cold-expert kernels" ON)
option(HUATENG_ENABLE_AVX2   "Enable AVX2+FMA CPU cold-expert kernels (when AVX-512 is OFF)" ON)
option(HUATENG_ENABLE_URING  "Enable Linux io_uring O_DIRECT Engram backend" ON)
option(HUATENG_ENABLE_NUMA   "Enable libnuma strict socket memory binding" ON)

find_package(Threads REQUIRED)

set(HUATENG_CXX_FLAGS -O3 -fopenmp -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter)
if(HUATENG_ENABLE_AVX512)
    list(APPEND HUATENG_CXX_FLAGS -mavx512f -mavx512bw -mavx512vl -mavx512dq -mfma -mf16c)
    add_compile_definitions(HUATENG_HAS_AVX512=1)
elseif(HUATENG_ENABLE_AVX2)
    list(APPEND HUATENG_CXX_FLAGS -mavx2 -mfma -mf16c -mbmi2 -mpopcnt -mlzcnt)
endif()

set(HUATENG_EXTRA_LIBS "")
if(HUATENG_ENABLE_URING)
    find_library(URING_LIB uring)
    if(URING_LIB)
        list(APPEND HUATENG_EXTRA_LIBS ${URING_LIB})
        add_compile_definitions(HUATENG_HAS_URING=1)
    endif()
endif()

if(HUATENG_ENABLE_NUMA)
    find_library(NUMA_LIB numa)
    if(NUMA_LIB)
        list(APPEND HUATENG_EXTRA_LIBS ${NUMA_LIB})
        add_compile_definitions(HUATENG_HAS_NUMA=1)
    endif()
endif()

set(HUATENG_GPU_SOURCES
    src/cuda/sm75_dequant_gemv.cu
    src/cuda/sm75_ihc_norm.cu
    src/cuda/sm75_mailbox_sync.cu
    src/cuda/sm75_adapter.cu
    src/cuda/sm75_ops_extra.cu
    src/cuda/sm75_mla_full.cu
    src/cuda/sm75_tp4_allreduce.cu
    src/cuda/sm75_w4a8_prefill.cu
    src/cuda/sm75_spec_verify.cu
    src/cuda/sm75_dsa_indexer.cu
    src/cuda/sm75_anyres_vit.cu
    src/cuda/sm75_engram.cu
)

set(HUATENG_CPP_SOURCES
    src/config.cpp
    src/loader.cpp
    src/tokenizer.cpp
    src/adapter.cpp
    src/memory_tier.cpp
    src/engram.cpp
    src/kv_cache.cpp
    src/cpu/avx512_kernels.cpp
    src/cpu/numa_worker_pool.cpp
    src/runtime/sampler.cpp
    src/runtime/spec_mem.cpp
    src/runtime/salience_guard.cpp
    src/runtime/json_fsm.cpp
    src/runtime/dfly_drafter.cpp
    src/runtime/hy41_layer.cpp
    src/runtime/hy41_runner.cpp
    src/runtime/tp4_loader.cpp
    src/runtime/tp4_decode.cpp
    src/runtime/tp4_prefill.cpp
    src/runtime/tp4_spec.cpp
    src/runtime/tp4_batch_sched.cpp
    src/runtime/tp4_multimodal.cpp
    src/runtime/tp4_engram.cpp
    src/runtime/tp4_extended_ops.cpp
    src/runtime/openai_protocol.cpp
    src/runtime/server_openai.cpp
    src/runtime/extended_routes.cpp
    src/runtime/engine.cpp
)

if(HUATENG_BACKEND STREQUAL "HIP")
    set(HUATENG_HIP_ARCH "gfx1100" CACHE STRING "AMD ROCm GPU target architecture (e.g. gfx1100)")
    find_library(AMDHIP64_LIB amdhip64 HINTS /opt/rocm/lib /usr/lib/x86_64-linux-gnu REQUIRED)
    list(APPEND HUATENG_CXX_FLAGS -Wno-unused-result -Wno-unused-value)
    set(HUATENG_HIP_FLAGS
        -x hip
        --offload-arch=${HUATENG_HIP_ARCH}
        -O3
        -ffast-math
        -std=c++17
        -DHUATENG_USE_HIP=1
        -D__HIP_PLATFORM_AMD__=1
        -Wno-unused-parameter
        -Wno-unused-function
        -Wno-unused-result
        -Wno-unused-value
    )
    set_source_files_properties(${HUATENG_GPU_SOURCES} tests/bench_hardware.cu PROPERTIES
        LANGUAGE CXX
        COMPILE_OPTIONS "${HUATENG_HIP_FLAGS}"
    )

    add_library(huateng_core STATIC ${HUATENG_CPP_SOURCES} ${HUATENG_GPU_SOURCES})
    target_compile_definitions(huateng_core PUBLIC HUATENG_USE_HIP=1 __HIP_PLATFORM_AMD__=1)
    target_include_directories(huateng_core PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include/huateng/hip_shim
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        /opt/rocm/include
    )
    set_source_files_properties(${HUATENG_CPP_SOURCES} PROPERTIES
        COMPILE_OPTIONS "${HUATENG_CXX_FLAGS}"
    )
    target_link_libraries(huateng_core PUBLIC
        ${AMDHIP64_LIB}
        Threads::Threads
        ${HUATENG_EXTRA_LIBS}
    )
    target_link_options(huateng_core PUBLIC -fopenmp)

    add_executable(huateng src/main.cpp)
    target_link_libraries(huateng PRIVATE huateng_core)
    target_compile_options(huateng PRIVATE ${HUATENG_CXX_FLAGS})

    add_executable(huateng_bench tests/bench_hardware.cu)
    target_link_libraries(huateng_bench PRIVATE huateng_core)
else()
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # Default to SM75 (RTX 2080 Ti Turing); override via -DCMAKE_CUDA_ARCHITECTURES="75;89;120"
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()

    find_package(CUDAToolkit REQUIRED)

    add_library(huateng_core STATIC ${HUATENG_CPP_SOURCES} ${HUATENG_GPU_SOURCES})
    target_include_directories(huateng_core PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    target_compile_options(huateng_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${HUATENG_CXX_FLAGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo -Xptxas=-v -Xcompiler=-fopenmp>
    )
    target_link_libraries(huateng_core PUBLIC
        CUDA::cudart
        Threads::Threads
        gomp
        ${HUATENG_EXTRA_LIBS}
    )

    # Main CLI binary
    add_executable(huateng src/main.cpp)
    target_link_libraries(huateng PRIVATE huateng_core)
    target_compile_options(huateng PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${HUATENG_CXX_FLAGS}>)

    # Hardware benchmark & parity verification binary
    add_executable(huateng_bench tests/bench_hardware.cu)
    target_link_libraries(huateng_bench PRIVATE huateng_core)
    target_compile_options(huateng_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${HUATENG_CXX_FLAGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
    )
endif()
