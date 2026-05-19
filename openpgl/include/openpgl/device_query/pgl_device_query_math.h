// Copyright 2026
// SPDX-License-Identifier: Apache-2.0
//
// Tiny vector / scalar math helpers for the device-callable sampler.
//
// Header-only. C++14-compatible. Backend portability:
//   - On CUDA / OptiX / HIP these compile to the natural device intrinsics
//     (CUDA's __sinf etc. are picked up via <math.h>'s overloads in device
//     code).
//   - On CPU they expand to libm calls.
//
// Anything that needs an OPENPGL_DEVICE_INLINE goes through the macro in
// pgl_device_attrs.h; this header pulls that in so callers don't have to.

#ifndef OPENPGL_DEVICE_QUERY_MATH_H
#define OPENPGL_DEVICE_QUERY_MATH_H

#include "pgl_device_attrs.h"

#include <math.h>
#include <stdint.h>

namespace openpgl {
namespace device {

/* ---------------------------------------------------------------------- */
/* Constants                                                              */
/* ---------------------------------------------------------------------- */

/** Half of the unit-disk integral; used as the vMF normalization when
 *  kappa = 0. Matches OpenPGL's `ONE_OVER_FOUR_PI`. */
#define PGL_DEVICE_ONE_OVER_FOUR_PI 0.07957747154594766788f

/** Two pi as a float literal; matches OpenPGL's `2.0f*M_PI` usage. */
#define PGL_DEVICE_TWO_PI 6.28318530717958647693f

/* ---------------------------------------------------------------------- */
/* vec2f / vec3f POD types                                                */
/* ---------------------------------------------------------------------- */

struct vec2f
{
    float x, y;
};

struct vec3f
{
    float x, y, z;
};

OPENPGL_DEVICE_INLINE vec2f make_vec2f(float x, float y)
{
    vec2f v; v.x = x; v.y = y; return v;
}

OPENPGL_DEVICE_INLINE vec3f make_vec3f(float x, float y, float z)
{
    vec3f v; v.x = x; v.y = y; v.z = z; return v;
}

OPENPGL_DEVICE_INLINE vec3f add(vec3f a, vec3f b)
{
    return make_vec3f(a.x + b.x, a.y + b.y, a.z + b.z);
}

OPENPGL_DEVICE_INLINE vec3f sub(vec3f a, vec3f b)
{
    return make_vec3f(a.x - b.x, a.y - b.y, a.z - b.z);
}

OPENPGL_DEVICE_INLINE vec3f mul(vec3f a, float s)
{
    return make_vec3f(a.x * s, a.y * s, a.z * s);
}

OPENPGL_DEVICE_INLINE float dot(vec3f a, vec3f b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

OPENPGL_DEVICE_INLINE vec3f cross(vec3f a, vec3f b)
{
    return make_vec3f(a.y * b.z - a.z * b.y,
                      a.z * b.x - a.x * b.z,
                      a.x * b.y - a.y * b.x);
}

OPENPGL_DEVICE_INLINE float length(vec3f a)
{
    return sqrtf(a.x * a.x + a.y * a.y + a.z * a.z);
}

OPENPGL_DEVICE_INLINE vec3f normalize_or(vec3f a, vec3f fallback)
{
    const float l = length(a);
    if (l > 0.f) {
        const float inv = 1.f / l;
        return make_vec3f(a.x * inv, a.y * inv, a.z * inv);
    }
    return fallback;
}

OPENPGL_DEVICE_INLINE float select_axis(vec3f p, uint32_t axis)
{
    /* axis values are 0/1/2; branchless on most compilers. */
    return axis == 0u ? p.x : (axis == 1u ? p.y : p.z);
}

OPENPGL_DEVICE_INLINE float clampf(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

OPENPGL_DEVICE_INLINE float minf(float a, float b) { return a < b ? a : b; }
OPENPGL_DEVICE_INLINE float maxf(float a, float b) { return a > b ? a : b; }

OPENPGL_DEVICE_INLINE void device_sincos(float x, float* s, float* c)
{
    /* CUDA provides __sincosf; on host we fall back to two libm calls. The
     * device path picks up its own intrinsic via the math.h overloads when
     * compiled by nvcc. */
#if defined(__CUDA_ARCH__) || defined(__HIPCC__)
    ::sincosf(x, s, c);
#else
    *s = sinf(x);
    *c = cosf(x);
#endif
}

/* ---------------------------------------------------------------------- */
/* Orthonormal frame around `N`                                           */
/* ---------------------------------------------------------------------- */

/**
 * Build an orthonormal basis whose z-axis is the (assumed unit-length)
 * vector `N`. Returns the basis as three vectors `dx`, `dy`, `dz=N`.
 *
 * Mirrors `embree::frame(const T& N)` (linearspace3.h) which uses the
 * larger of two candidate dx-axes to avoid numerical degeneracy when one
 * of N's components is small. We need bit-for-bit parity with that
 * routine because the PAVMM sampler picks lobe-local directions in the
 * frame's local space and any axis ambiguity changes which samples are
 * generated for a given (u, lobe) input.
 */
OPENPGL_DEVICE_INLINE void make_frame(vec3f N, vec3f* dx, vec3f* dy, vec3f* dz)
{
    const vec3f dx0 = make_vec3f(0.f,   N.z, -N.y);
    const vec3f dx1 = make_vec3f(-N.z,  0.f,  N.x);
    const float d0  = dot(dx0, dx0);
    const float d1  = dot(dx1, dx1);
    const vec3f pick = (d0 > d1) ? dx0 : dx1;
    const float pickLen = length(pick);
    const float inv = pickLen > 0.f ? (1.f / pickLen) : 0.f;
    const vec3f x = make_vec3f(pick.x * inv, pick.y * inv, pick.z * inv);
    const vec3f c = cross(N, x);
    const float cLen = length(c);
    const float invC = cLen > 0.f ? (1.f / cLen) : 0.f;
    const vec3f y = make_vec3f(c.x * invC, c.y * invC, c.z * invC);
    *dx = x;
    *dy = y;
    *dz = N;
}

/**
 * Transform a vector from frame-local space to world space using
 * an orthonormal basis previously built by `make_frame`. Matches
 * `embree::LinearSpace3<T>::operator*(const T&)`:
 *
 *     world = dx * v.x + dy * v.y + dz * v.z
 */
OPENPGL_DEVICE_INLINE vec3f frame_to_world(vec3f dx, vec3f dy, vec3f dz, vec3f v)
{
    return make_vec3f(dx.x * v.x + dy.x * v.y + dz.x * v.z,
                      dx.y * v.x + dy.y * v.y + dz.y * v.z,
                      dx.z * v.x + dy.z * v.y + dz.z * v.z);
}

}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_QUERY_MATH_H */
