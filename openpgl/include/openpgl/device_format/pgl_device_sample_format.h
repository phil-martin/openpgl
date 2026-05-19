// Copyright 2026 (additions for the device-format proposal).
// SPDX-License-Identifier: Apache-2.0
//
// Wire format for OpenPGL training samples produced on a device-side
// (CUDA / OptiX / HIP / Metal / SYCL) integrator and downloaded to a host
// `openpgl::cpp::SampleStorage`.
//
// This complements pgl_device_format.h. That header describes the read-only
// snapshot of a trained Field that the device consumes for guided sampling;
// this header describes the WRITE side — how the device records path
// segments and back-propagates them into PGLSampleData entries that the
// host can `memcpy` into SampleStorage.
//
// This header is C99-compatible and contains only POD structs and
// fixed-width integer types. It is intentionally usable from CUDA/HIP/Metal
// kernels: do not pull in <vector>, <string>, or any other C++ STL here.
//
// See docs/02-wire-format.md for the prose spec.

#ifndef OPENPGL_DEVICE_SAMPLE_FORMAT_H
#define OPENPGL_DEVICE_SAMPLE_FORMAT_H

#if defined(__cplusplus)
#include <cstdint>
#else
#include <stdint.h>
#endif

#include "pgl_device_format.h" /* For section-align + pgl_point3f / pgl_vec3f */
#include "../data.h"           /* For PGLSampleData (the host-side struct we wire-up to) */

#ifdef __cplusplus
extern "C" {
#endif

/* Lock the host-side PGLSampleData layout that the device buffer copies into.
 * If this assertion ever trips, the wire-format consumer needs to be updated
 * alongside whatever change shifted PGLSampleData's layout. */
#if defined(__cplusplus)
static_assert(sizeof(PGLSampleData) == 40,
              "PGLSampleData must remain 40 bytes for the device sample wire format");
#endif

/* ---------------------------------------------------------------------- */
/* Constants                                                              */
/* ---------------------------------------------------------------------- */

/** Sample-buffer header magic: little-endian 'PGSF' (Path Guiding Sample Format). */
#define PGL_DEVICE_SAMPLE_MAGIC   ((uint32_t)0x46534750u)

/** Current wire-format version. Bump on any layout change in this header. */
#define PGL_DEVICE_SAMPLE_VERSION ((uint32_t)1u)

/** Per-segment flag bits. Match the bits the host serializer uses on the
 *  PGLPathSegmentData -> PGLSampleData reduction. */
enum
{
    /** Segment scattered inside a volume rather than on a surface. */
    PGL_DEVICE_SEGMENT_FLAG_VOLUME_SCATTER = 1u << 0,
    /** Scattering at this segment was a delta-Dirac event (perfect
     *  mirror / glass). Excludes segment from training. */
    PGL_DEVICE_SEGMENT_FLAG_IS_DELTA       = 1u << 1
};

/* ---------------------------------------------------------------------- */
/* Per-path scratch: one entry per surface/volume vertex along a path     */
/* ---------------------------------------------------------------------- */

/**
 * A subset of openpgl::cpp::PathSegmentData kept on device, sized to be
 * the working set during a single path's bounces. The integrator records
 * one entry per surface/volume scatter event; on path termination a
 * single backwards walk consumes the scratch and emits per-vertex
 * PGLSampleData entries into the global pgl_device_sample_buffer.
 *
 * Differences vs PGLPathSegmentData on the host (openpgl/include/openpgl/data.h):
 *   - No `regionPtr` — that's a host pointer we cannot meaningfully carry
 *     on the device. The host can resolve region affinity from the sample
 *     position when it ingests the SampleData into SampleStorage.
 *   - Booleans are packed into `flags` (one uint32_t) rather than two
 *     separate `bool` fields, both for size and so the C99-compatible
 *     layout doesn't depend on a compiler's bool ABI.
 *   - `distance` made explicit (PathSegmentData had it commented out but
 *     the backprop needs it to compute the SampleData distance field).
 *
 * Layout: 128 bytes, 16-byte aligned. The size is deliberate — it lets a
 * per-path scratch buffer of length `max_bounce + transparent_max_bounce +
 * 3` (= ~16 in typical Cycles scenes) fit in ~2 KB of integrator state per
 * path, which is comparable to the ssd/vsd scratch we already pay.
 */
typedef struct pgl_device_path_segment
{
    /** Position the segment originates from (surface or in-volume). */
    pgl_point3f position;

    /** Direction toward the NEXT segment's position. Sampled per the
     *  BSDF/phase, post-MIS. */
    pgl_vec3f direction_in;

    /** Direction toward the PREVIOUS segment's position (effectively
     *  the negated outgoing ray direction at this vertex). */
    pgl_vec3f direction_out;

    /** Shading normal at `position` on surfaces. In volumes this is any
     *  consistent direction — the host code doesn't dereference it for
     *  volume samples. */
    pgl_vec3f normal;

    /** BSDF*cos / phase eval divided by pdf_direction_in. RGB. */
    pgl_vec3f scattering_weight;

    /** Transmittance from this segment's position to the next, divided
     *  by the distance-sampling PDF (for participating media). RGB. */
    pgl_vec3f transmittance_weight;

    /** Direct (emissive) contribution at `position` toward `direction_out`. */
    pgl_vec3f direct_contribution;

    /** Scattered contribution (e.g. NEE / dipole subsurface). */
    pgl_vec3f scattered_contribution;

    /** PDF used to sample `direction_in` at `position`. */
    float pdf_direction_in;

    /** MIS weight applied to `direct_contribution`. */
    float mi_weight;

    /** Probability of surviving Russian Roulette at this segment. */
    float russian_roulette_probability;

    /** Relative IOR (eta) of the material at `position`. */
    float eta;

    /** Surface roughness or, in volumes, mean cosine of the phase function. */
    float roughness;

    /** Distance from `position` to the next segment's position (or to
     *  the light, for the terminal segment). */
    float distance;

    /** Bitfield of PGL_DEVICE_SEGMENT_FLAG_*. */
    uint32_t flags;

    /** Padding to keep this struct at exactly 128 bytes for predictable
     *  GPU coalescing. Must be zero. */
    uint32_t reserved;
} pgl_device_path_segment;

#if defined(__cplusplus)
static_assert(sizeof(pgl_device_path_segment) == 128,
              "pgl_device_path_segment must be exactly 128 bytes");
#endif

/* ---------------------------------------------------------------------- */
/* Device-wide sample buffer: GPU writes here, host reads to SampleStorage */
/* ---------------------------------------------------------------------- */

/**
 * Layout:
 *   [0]                             pgl_device_sample_buffer_header
 *   [offset_surface_samples]        PGLSampleData[surface_capacity]
 *   [offset_volume_samples]         PGLSampleData[volume_capacity]
 *
 * Sections are independently 16-byte aligned. `surface_count` and
 * `volume_count` are updated atomically by the device (one `atomicAdd`
 * per emit) and bounded by `surface_capacity` / `volume_capacity` —
 * writes past capacity must be silently dropped. Training is robust to
 * dropped samples; the host treats the buffer as authoritative up to the
 * reported counts.
 *
 * The host allocates and resets the buffer once per training iteration
 * (zero `surface_count` and `volume_count`) and downloads it at iteration
 * end. The PGLSampleData payload matches openpgl::cpp::SampleData
 * byte-for-byte (40 bytes), so the host can `memcpy` directly into
 * SampleStorage without translation.
 *
 * Initial sizing heuristic (from docs/01-plan.md §M4): cap surface_capacity
 * and volume_capacity at pixels * spp_per_iter * max_bounces * 1.5, then
 * scale down if device memory pressure exceeds budget.
 */
typedef struct pgl_device_sample_buffer_header
{
    uint32_t magic;
    uint32_t version;

    /** Number of PGLSampleData entries currently written into the surface
     *  section. Atomically incremented by the device on every emit; cleared
     *  by the host between iterations. Bounded by `surface_capacity`. */
    uint32_t surface_count;

    /** Same as `surface_count` for volume samples. */
    uint32_t volume_count;

    /** Reserved capacity for surface samples. */
    uint32_t surface_capacity;

    /** Reserved capacity for volume samples. */
    uint32_t volume_capacity;

    /** Byte offset from start of buffer to surface PGLSampleData array. */
    uint32_t offset_surface_samples;

    /** Byte offset from start of buffer to volume PGLSampleData array. */
    uint32_t offset_volume_samples;

    /** Total byte size of the buffer including header + both sections.
     *  Equals `offset_volume_samples + volume_capacity * 40`. */
    uint32_t total_size;

    /** Reserved; must be zero. Brings the header to 48 bytes (16-byte
     *  aligned) so the surface_samples section can start at offset 48
     *  on the smallest reasonable budget. */
    uint32_t reserved[3];
} pgl_device_sample_buffer_header;

#if defined(__cplusplus)
static_assert(sizeof(pgl_device_sample_buffer_header) == 48,
              "pgl_device_sample_buffer_header must be exactly 48 bytes");
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OPENPGL_DEVICE_SAMPLE_FORMAT_H */
