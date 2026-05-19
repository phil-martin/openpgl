// Copyright 2026
// SPDX-License-Identifier: Apache-2.0
//
// Internal helper: walks an in-memory Field and writes the on-device wire
// format defined in `openpgl/device_format/pgl_device_format.h`.
//
// This header is included by the SurfaceVolumeField translation units that
// happen to be instantiated for PAVMM/VMM directional distributions. The
// DQT instantiation gets an overload that returns 0 (unsupported).

#pragma once

#include "../openpgl_common.h"

#include "../include/openpgl/device_format/pgl_device_format.h"

#include "../directional/vmm/ParallaxAwareVonMisesFisherMixture.h"
#include "../spatial/kdtree/KDTree.h"

#include <cstring>

namespace openpgl
{
namespace device_snapshot
{

inline uint32_t alignUp(uint32_t v, uint32_t a)
{
    return (v + (a - 1u)) & ~(a - 1u);
}

/// Returns the size (in bytes) of one full PAVMM mixture record (header + 32
/// lobes). Independent of how many components are actually populated.
inline uint32_t pavmmMixtureBytes()
{
    return uint32_t(sizeof(pgl_device_pavmm_mixture) +
                    PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS *
                        sizeof(pgl_device_pavmm_lobe));
}

/// Layout descriptor: the offsets and sizes of every section in the buffer
/// for a given (num_surface_nodes, num_volume_nodes, num_surface_leaves,
/// num_volume_leaves) combination.
struct Layout
{
    uint32_t num_surface_kdtree_nodes;
    uint32_t num_volume_kdtree_nodes;
    uint32_t num_surface_leaves;
    uint32_t num_volume_leaves;

    uint32_t offset_surface_kdtree_nodes;
    uint32_t offset_volume_kdtree_nodes;
    uint32_t offset_surface_leaf_meta;
    uint32_t offset_volume_leaf_meta;
    uint32_t offset_surface_mixtures;
    uint32_t offset_volume_mixtures;

    uint32_t total_size;
};

inline Layout computeLayout(uint32_t numSurfaceNodes,
                            uint32_t numVolumeNodes,
                            uint32_t numSurfaceLeaves,
                            uint32_t numVolumeLeaves)
{
    Layout L{};
    L.num_surface_kdtree_nodes = numSurfaceNodes;
    L.num_volume_kdtree_nodes  = numVolumeNodes;
    L.num_surface_leaves       = numSurfaceLeaves;
    L.num_volume_leaves        = numVolumeLeaves;

    const uint32_t mixBytes = pavmmMixtureBytes();
    const uint32_t A        = PGL_DEVICE_FORMAT_SECTION_ALIGN;

    uint32_t off = alignUp(uint32_t(sizeof(pgl_device_field_header)), A);
    L.offset_surface_kdtree_nodes = off;
    off += numSurfaceNodes * uint32_t(sizeof(pgl_device_kdtree_node));
    off = alignUp(off, A);

    L.offset_volume_kdtree_nodes = off;
    off += numVolumeNodes * uint32_t(sizeof(pgl_device_kdtree_node));
    off = alignUp(off, A);

    L.offset_surface_leaf_meta = off;
    off += numSurfaceLeaves * uint32_t(sizeof(pgl_device_leaf_meta));
    off = alignUp(off, A);

    L.offset_volume_leaf_meta = off;
    off += numVolumeLeaves * uint32_t(sizeof(pgl_device_leaf_meta));
    off = alignUp(off, A);

    L.offset_surface_mixtures = off;
    off += numSurfaceLeaves * mixBytes;
    off = alignUp(off, A);

    L.offset_volume_mixtures = off;
    off += numVolumeLeaves * mixBytes;
    off = alignUp(off, A);

    L.total_size = off;
    return L;
}

/// Returns a pointer to the i-th PAVMM mixture inside a contiguous mixtures
/// section. `base` points at the first mixture's header.
inline pgl_device_pavmm_mixture* mixtureAt(uint8_t* base, uint32_t i)
{
    return reinterpret_cast<pgl_device_pavmm_mixture*>(
        base + i * pavmmMixtureBytes());
}

inline pgl_device_pavmm_lobe* lobesOf(pgl_device_pavmm_mixture* m)
{
    return reinterpret_cast<pgl_device_pavmm_lobe*>(m + 1);
}

/// Flatten a PAVMM mixture's SoA `embree::vfloat<VecSize>` storage into the
/// device's AoS lobe array. Always writes `MaxComp` lobes; unused slots have
/// `weight = 0`.
template <int VecSize, int MaxComp, bool UseParallax>
inline void writeMixture(
    const ParallaxAwareVonMisesFisherMixture<VecSize, MaxComp, UseParallax>& d,
    pgl_device_pavmm_mixture* outHeader)
{
    outHeader->num_components = uint32_t(d.getNumComponents());
    outHeader->pad[0] = outHeader->pad[1] = outHeader->pad[2] = 0;

    pgl_device_pavmm_lobe* lobes = lobesOf(outHeader);

    /* Initialise every lobe to a zero-weight, sentinel-safe record so that
     * a malformed mixture (e.g. one with NumComponents below MaxComp)
     * doesn't leak undefined values into unused slots. */
    for (int k = 0; k < MaxComp; ++k)
    {
        lobes[k].weight             = 0.f;
        lobes[k].kappa              = 0.f;
        lobes[k].mean_direction[0]  = 0.f;
        lobes[k].mean_direction[1]  = 0.f;
        lobes[k].mean_direction[2]  = 1.f;
        lobes[k].normalization      = 0.f;
        lobes[k].e_minus_2_kappa    = 1.f;
        lobes[k].mean_cosine        = 0.f;
        lobes[k].distance           = 0.f;
        lobes[k].reserved           = 0u;
    }

    const int numComponents = int(d.getNumComponents());
    for (int k = 0; k < numComponents; ++k)
    {
        const int vec  = k / VecSize;
        const int lane = k % VecSize;

        lobes[k].weight             = d._weights[vec][lane];
        lobes[k].kappa              = d._kappas[vec][lane];
        lobes[k].mean_direction[0]  = d._meanDirections[vec].x[lane];
        lobes[k].mean_direction[1]  = d._meanDirections[vec].y[lane];
        lobes[k].mean_direction[2]  = d._meanDirections[vec].z[lane];
        lobes[k].normalization      = d._normalizations[vec][lane];
        lobes[k].e_minus_2_kappa    = d._eMinus2Kappa[vec][lane];
        lobes[k].mean_cosine        = d._meanCosines[vec][lane];
        lobes[k].distance           = UseParallax ? d._distances[vec][lane]
                                                   : 0.f;
        lobes[k].reserved           = 0u;
    }
}

/// Flatten one of the two halves (surface or volume) of a Field into the
/// already-allocated buffer regions. `nodesOut` must point at room for
/// `field.getSpatialStructure().getNumNodes()` kd-tree nodes, `leafMetaOut`
/// at room for `field.getRegionStorage().size()` leaf-meta entries, and
/// `mixturesOut` at room for `field.getRegionStorage().size()` mixtures
/// (header + 32 lobes each).
template <typename TField>
inline void writeFieldHalf(const TField& field,
                           pgl_device_kdtree_node* nodesOut,
                           pgl_device_leaf_meta*   leafMetaOut,
                           uint8_t*                mixturesOut)
{
    /* Tree topology — KDNode and pgl_device_kdtree_node are bit-identical
     * (and the size assertion in the header enforces that), so a memcpy
     * is the spec-compliant write. */
    const auto& tree = field.getSpatialStructure();
    const size_t numNodes = tree.getNumNodes();
    for (size_t i = 0; i < numNodes; ++i)
    {
        const KDNode& n = tree.getNode(i);
        nodesOut[i].split_position        = n.splitPosition;
        nodesOut[i].split_dim_and_node_idx = n.splitDimAndNodeIdx;
    }

    /* Per-leaf metadata + mixture. Region indices are dense; the i-th entry
     * of the region storage corresponds to leaf data index i. */
    const auto& regions = field.getRegionStorage();
    const size_t numLeaves = regions.size();
    for (size_t i = 0; i < numLeaves; ++i)
    {
        const auto& r = regions[i].first;

        leafMetaOut[i].mixture_index = uint32_t(i);
        leafMetaOut[i].sample_count  = uint32_t(regions[i].second.size());
        leafMetaOut[i].flags         = r.valid ? PGL_DEVICE_LEAF_FLAG_READY : 0u;
        leafMetaOut[i].pad0          = 0;
        leafMetaOut[i].pivot_position[0] = r.distribution._pivotPosition[0];
        leafMetaOut[i].pivot_position[1] = r.distribution._pivotPosition[1];
        leafMetaOut[i].pivot_position[2] = r.distribution._pivotPosition[2];
        leafMetaOut[i].pad1          = 0;

        writeMixture(r.distribution,
                     mixtureAt(mixturesOut, uint32_t(i)));
    }
}

/// Compute the byte size a snapshot would take for a SurfaceVolumeField that
/// has `surface` and `volume` member fields.
template <typename TField>
inline size_t snapshotSize(const TField& surface, const TField& volume)
{
    const Layout L = computeLayout(
        uint32_t(surface.getSpatialStructure().getNumNodes()),
        uint32_t(volume.getSpatialStructure().getNumNodes()),
        uint32_t(surface.getRegionStorage().size()),
        uint32_t(volume.getRegionStorage().size()));
    return L.total_size;
}

/// Top-level entry. Writes a full snapshot for a SurfaceVolumeField into
/// `buffer`. Returns the number of bytes written, or 0 on error
/// (insufficient buffer size, etc).
template <typename TField, bool UseParallax>
inline size_t writeSnapshot(const TField& surface,
                            const TField& volume,
                            void* buffer,
                            size_t bufferSize)
{
    if (!buffer)
        return 0;

    const Layout L = computeLayout(
        uint32_t(surface.getSpatialStructure().getNumNodes()),
        uint32_t(volume.getSpatialStructure().getNumNodes()),
        uint32_t(surface.getRegionStorage().size()),
        uint32_t(volume.getRegionStorage().size()));

    if (bufferSize < L.total_size)
        return 0;

    std::memset(buffer, 0, L.total_size);

    pgl_device_field_header* hdr =
        reinterpret_cast<pgl_device_field_header*>(buffer);
    hdr->magic                       = PGL_DEVICE_FORMAT_MAGIC;
    hdr->version                     = PGL_DEVICE_FORMAT_VERSION;
    hdr->distribution_type           = uint32_t(
        UseParallax
            ? PGL_DEVICE_DISTRIBUTION_PARALLAX_AWARE_VMM
            : PGL_DEVICE_DISTRIBUTION_VMM);
    hdr->max_components              = PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS;

    hdr->num_surface_kdtree_nodes    = L.num_surface_kdtree_nodes;
    hdr->num_volume_kdtree_nodes     = L.num_volume_kdtree_nodes;
    hdr->num_surface_leaves          = L.num_surface_leaves;
    hdr->num_volume_leaves           = L.num_volume_leaves;

    hdr->flags = UseParallax
                    ? PGL_DEVICE_FORMAT_FLAG_PARALLAX_COMPENSATION
                    : 0u;

    const BBox surfaceBounds = surface.getSceneBounds();
    const BBox volumeBounds  = volume.getSceneBounds();
    /* Surface and volume bounds are set identically in
     * `SurfaceVolumeField::setSceneBounds`, but defensively merge them. */
    Vector3 lo = surfaceBounds.lower;
    Vector3 up = surfaceBounds.upper;
    lo.x = std::min(lo.x, volumeBounds.lower.x);
    lo.y = std::min(lo.y, volumeBounds.lower.y);
    lo.z = std::min(lo.z, volumeBounds.lower.z);
    up.x = std::max(up.x, volumeBounds.upper.x);
    up.y = std::max(up.y, volumeBounds.upper.y);
    up.z = std::max(up.z, volumeBounds.upper.z);
    hdr->scene_bound_min[0] = lo.x;
    hdr->scene_bound_min[1] = lo.y;
    hdr->scene_bound_min[2] = lo.z;
    hdr->scene_bound_max[0] = up.x;
    hdr->scene_bound_max[1] = up.y;
    hdr->scene_bound_max[2] = up.z;

    hdr->offset_surface_kdtree_nodes = L.offset_surface_kdtree_nodes;
    hdr->offset_volume_kdtree_nodes  = L.offset_volume_kdtree_nodes;
    hdr->offset_surface_leaf_meta    = L.offset_surface_leaf_meta;
    hdr->offset_volume_leaf_meta     = L.offset_volume_leaf_meta;
    hdr->offset_surface_mixtures     = L.offset_surface_mixtures;
    hdr->offset_volume_mixtures      = L.offset_volume_mixtures;
    hdr->total_size                  = L.total_size;

    uint8_t* base = reinterpret_cast<uint8_t*>(buffer);
    writeFieldHalf(
        surface,
        reinterpret_cast<pgl_device_kdtree_node*>(base + L.offset_surface_kdtree_nodes),
        reinterpret_cast<pgl_device_leaf_meta*>  (base + L.offset_surface_leaf_meta),
        base + L.offset_surface_mixtures);
    writeFieldHalf(
        volume,
        reinterpret_cast<pgl_device_kdtree_node*>(base + L.offset_volume_kdtree_nodes),
        reinterpret_cast<pgl_device_leaf_meta*>  (base + L.offset_volume_leaf_meta),
        base + L.offset_volume_mixtures);

    return L.total_size;
}

}  // namespace device_snapshot
}  // namespace openpgl
