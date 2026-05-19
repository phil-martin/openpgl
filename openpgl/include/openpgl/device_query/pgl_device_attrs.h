// Copyright 2026
// SPDX-License-Identifier: Apache-2.0
//
// Backend attribute macros for the device-callable OpenPGL sampler.
// Isolating the backend-specific names here keeps the rest of the
// device_query headers free of #ifdef noise.

#ifndef OPENPGL_DEVICE_ATTRS_H
#define OPENPGL_DEVICE_ATTRS_H

#if defined(__CUDA_ARCH__) || defined(__CUDACC__) || defined(__OPTIX__)
#  define OPENPGL_DEVICE_INLINE __device__ __forceinline__
#elif defined(__HIPCC__)
#  define OPENPGL_DEVICE_INLINE __device__ __forceinline__
#elif defined(SYCL_LANGUAGE_VERSION)
#  define OPENPGL_DEVICE_INLINE [[clang::always_inline]] inline
#elif defined(__METAL_VERSION__)
#  define OPENPGL_DEVICE_INLINE thread inline __attribute__((always_inline))
#else
#  define OPENPGL_DEVICE_INLINE inline
#endif

#endif  /* OPENPGL_DEVICE_ATTRS_H */
