// Copyright 2026
// SPDX-License-Identifier: Apache-2.0
//
// kd-tree descent for the device wire format.
//
// We deliberately do *not* implement OpenPGL's stochastic NN lookup
// (`m_useStochasticNNLookUp && *sample1D >= 0`). The device-side sampler
// uses the deterministic descent path that OpenPGL takes when sample1D<0;
// see `openpgl::Field::getRegion` in openpgl/field/Field.h:109. Cycles'
// CPU integrator passes a real sample1D, so when we cut this device
// path in, the host code needs to pass the same convention through to
// the device sampler. For Milestone 2 the deterministic descent matches
// the CPU reference's `Init(field, pos, sample1D=-1.f)` mode, which is
// what the round-trip tests use.

#ifndef OPENPGL_DEVICE_QUERY_KDTREE_H
#define OPENPGL_DEVICE_QUERY_KDTREE_H

#include "../device_format/pgl_device_format.h"
#include "pgl_device_query_math.h"

#include <stdint.h>

namespace openpgl {
namespace device {

/**
 * Descend a kd-tree section in the wire-format buffer. Caller passes the
 * byte offset and node count for either the surface or volume tree.
 *
 * Returns the leaf's data index (which is also the leaf-meta and mixture
 * array index, since the writer keeps those parallel). Returns
 * `0xFFFFFFFFu` if `pos` is outside the scene bounds or if the section is
 * empty.
 */
OPENPGL_DEVICE_INLINE uint32_t lookup_leaf_section(
    const pgl_device_field_header* hdr,
    const uint8_t* buffer,
    uint32_t offset_nodes,
    uint32_t num_nodes,
    vec3f pos)
{
    /* Bounds check matches CPU getRegion(): out-of-bounds positions yield
     * no leaf (and the kernel falls back to BSDF sampling). */
    if (pos.x < hdr->scene_bound_min[0] || pos.x > hdr->scene_bound_max[0] ||
        pos.y < hdr->scene_bound_min[1] || pos.y > hdr->scene_bound_max[1] ||
        pos.z < hdr->scene_bound_min[2] || pos.z > hdr->scene_bound_max[2])
        return 0xFFFFFFFFu;
    if (num_nodes == 0u)
        return 0xFFFFFFFFu;

    const pgl_device_kdtree_node* nodes =
        reinterpret_cast<const pgl_device_kdtree_node*>(buffer + offset_nodes);

    uint32_t idx = 0u;
    /* The 30-bit child/data index field caps at 2^30. We bound the loop at
     * the node count just in case a malformed snapshot creates a cycle. */
    for (uint32_t step = 0; step < num_nodes + 1u; ++step) {
        const pgl_device_kdtree_node n = nodes[idx];
        const uint32_t tag = n.split_dim_and_node_idx >> 30;
        const uint32_t low30 = n.split_dim_and_node_idx & 0x3FFFFFFFu;
        if (tag == 3u)
            return low30;
        const float p = select_axis(pos, tag);
        /* OpenPGL's KDTree::getDataIdxAtPos uses `pos[splitDim] >= pivot`
         * for the right-child choice. Match that exactly. */
        idx = low30 + (p >= n.split_position ? 1u : 0u);
    }
    return 0xFFFFFFFFu;
}

/// Descend the surface kd-tree and return the leaf data index for `pos`.
OPENPGL_DEVICE_INLINE uint32_t lookup_surface_leaf(
    const pgl_device_field_header* hdr,
    const uint8_t* buffer,
    vec3f pos)
{
    return lookup_leaf_section(hdr, buffer,
                               hdr->offset_surface_kdtree_nodes,
                               hdr->num_surface_kdtree_nodes, pos);
}

/// Volume-tree equivalent of `lookup_surface_leaf`.
OPENPGL_DEVICE_INLINE uint32_t lookup_volume_leaf(
    const pgl_device_field_header* hdr,
    const uint8_t* buffer,
    vec3f pos)
{
    return lookup_leaf_section(hdr, buffer,
                               hdr->offset_volume_kdtree_nodes,
                               hdr->num_volume_kdtree_nodes, pos);
}

}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_QUERY_KDTREE_H */
