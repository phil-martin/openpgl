// Copyright 2026 (additions for the device-trainer proposal).
// SPDX-License-Identifier: Apache-2.0
//
// Sample → leaf binning for the device trainer.
//
// One sample goes in, one leaf index comes out. The actual kd-descent
// lives in `device_query/pgl_device_query_kdtree.h` (the M2 helper that
// the GPU sampler already uses for guided sampling); this header just
// adds the per-sample wrapper the trainer's bin pass calls into.
//
// The CPU branch is what the M9.1 tests run; the GPU branch will be
// driven by a one-thread-per-sample kernel that calls
// `bin_sample_to_leaf` and writes `(leaf_idx, sample_idx)` into a
// uint64 array for a downstream radix-sort. Same code on both sides
// thanks to OPENPGL_DEVICE_INLINE.
//
// Header-only. C++14-compatible.

#ifndef OPENPGL_DEVICE_TRAIN_BIN_H
#define OPENPGL_DEVICE_TRAIN_BIN_H

#include "../data.h"  /* PGLSampleData::Flags::EInsideVolume */
#include "../device_format/pgl_device_format.h"
#include "../device_query/pgl_device_attrs.h"
#include "../device_query/pgl_device_query_kdtree.h"
#include "../device_query/pgl_device_query_math.h"

#include <stdint.h>

namespace openpgl {
namespace device {
namespace train {

/** Sentinel returned when the sample doesn't fall in any leaf — either
 *  out-of-scene-bounds or the corresponding kd-tree section is empty.
 *  Same sentinel as the M2 kd-descent's "no leaf" return. */
#define PGL_DEVICE_BIN_NO_LEAF 0xFFFFFFFFu

/**
 * Walk one sample through the device snapshot's kd-tree and return its
 * leaf data index. Routes to the surface or volume tree based on the
 * sample's `EInsideVolume` flag — matches the CPU's surface/volume
 * field split (`SurfaceVolumeField::updateField(surface, volume)`
 * processes each tree separately).
 *
 * Returns the leaf index (also a valid index into the matching
 * leaf-meta and mixture arrays) or `PGL_DEVICE_BIN_NO_LEAF` if no
 * leaf contains the sample's position.
 */
OPENPGL_DEVICE_INLINE uint32_t bin_sample_to_leaf(const pgl_device_field_header* hdr,
                                                  const uint8_t* buffer,
                                                  const PGLSampleData* sample)
{
    const vec3f pos = make_vec3f(sample->position.x,
                                 sample->position.y,
                                 sample->position.z);
    if (sample->flags & (uint32_t)PGLSampleData::EInsideVolume) {
        return lookup_volume_leaf(hdr, buffer, pos);
    }
    return lookup_surface_leaf(hdr, buffer, pos);
}

/**
 * Same as `bin_sample_to_leaf` but with an explicit surface/volume
 * selector. Useful when the caller has already split samples into
 * two arrays and doesn't need the per-sample flag check.
 */
OPENPGL_DEVICE_INLINE uint32_t bin_position_to_leaf(const pgl_device_field_header* hdr,
                                                    const uint8_t* buffer,
                                                    vec3f pos,
                                                    bool volume)
{
    if (volume) {
        return lookup_volume_leaf(hdr, buffer, pos);
    }
    return lookup_surface_leaf(hdr, buffer, pos);
}

}  // namespace train
}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_TRAIN_BIN_H */
