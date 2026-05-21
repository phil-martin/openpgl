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

/// Bytes per per-leaf sufficient-statistics record (header + 32 lobe stats).
inline uint32_t pavmmSuffStatsBytes()
{
    return uint32_t(sizeof(pgl_device_pavmm_suff_stats) +
                    PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS *
                        sizeof(pgl_device_pavmm_lobe_stats));
}

/// Bytes per per-leaf spatial-statistics record (one struct, fixed size).
inline uint32_t spatialStatsBytes()
{
    return uint32_t(sizeof(pgl_device_spatial_stats));
}

/// Bytes per per-leaf chi-square record (header + 32 lobe stats).
inline uint32_t chiSquareStatsBytes()
{
    return uint32_t(sizeof(pgl_device_chi_square_stats) +
                    PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS *
                        sizeof(pgl_device_chi_square_lobe_stats));
}

/// Layout descriptor: the offsets and sizes of every section in the buffer
/// for a given (num_surface_nodes, num_volume_nodes, num_surface_leaves,
/// num_volume_leaves) combination.
///
/// Sections marked v1.1 are only present when the writer was told to emit
/// trainer state (`include_suff_stats=true`); v1 writers leave the
/// matching offsets at 0 in the header so v1.1 readers know to skip the
/// load step and zero-initialise their EmStats instead.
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

    /// v1.1 — zero if not included in this snapshot.
    uint32_t offset_surface_suff_stats;
    uint32_t offset_volume_suff_stats;

    /// v1.1 — zero if not included in this snapshot.
    uint32_t offset_surface_spatial_stats;
    uint32_t offset_volume_spatial_stats;

    /// v1.2 — zero if not included in this snapshot.
    uint32_t offset_surface_chi_square_stats;
    uint32_t offset_volume_chi_square_stats;

    uint32_t total_size;
};

inline Layout computeLayout(uint32_t numSurfaceNodes,
                            uint32_t numVolumeNodes,
                            uint32_t numSurfaceLeaves,
                            uint32_t numVolumeLeaves,
                            bool include_suff_stats)
{
    Layout L{};
    L.num_surface_kdtree_nodes = numSurfaceNodes;
    L.num_volume_kdtree_nodes  = numVolumeNodes;
    L.num_surface_leaves       = numSurfaceLeaves;
    L.num_volume_leaves        = numVolumeLeaves;

    const uint32_t mixBytes  = pavmmMixtureBytes();
    const uint32_t statBytes = pavmmSuffStatsBytes();
    const uint32_t A         = PGL_DEVICE_FORMAT_SECTION_ALIGN;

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

    if (include_suff_stats) {
        L.offset_surface_suff_stats = off;
        off += numSurfaceLeaves * statBytes;
        off = alignUp(off, A);

        L.offset_volume_suff_stats = off;
        off += numVolumeLeaves * statBytes;
        off = alignUp(off, A);

        const uint32_t spatBytes = spatialStatsBytes();
        L.offset_surface_spatial_stats = off;
        off += numSurfaceLeaves * spatBytes;
        off = alignUp(off, A);

        L.offset_volume_spatial_stats = off;
        off += numVolumeLeaves * spatBytes;
        off = alignUp(off, A);

        const uint32_t chiBytes = chiSquareStatsBytes();
        L.offset_surface_chi_square_stats = off;
        off += numSurfaceLeaves * chiBytes;
        off = alignUp(off, A);

        L.offset_volume_chi_square_stats = off;
        off += numVolumeLeaves * chiBytes;
        off = alignUp(off, A);
    }
    else {
        L.offset_surface_suff_stats = 0u;
        L.offset_volume_suff_stats = 0u;
        L.offset_surface_spatial_stats = 0u;
        L.offset_volume_spatial_stats = 0u;
        L.offset_surface_chi_square_stats = 0u;
        L.offset_volume_chi_square_stats = 0u;
    }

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

inline pgl_device_pavmm_suff_stats* suffStatsAt(uint8_t* base, uint32_t i)
{
    return reinterpret_cast<pgl_device_pavmm_suff_stats*>(
        base + i * pavmmSuffStatsBytes());
}

inline pgl_device_pavmm_lobe_stats* lobeStatsOf(pgl_device_pavmm_suff_stats* s)
{
    return reinterpret_cast<pgl_device_pavmm_lobe_stats*>(s + 1);
}

inline pgl_device_spatial_stats* spatialStatsAt(uint8_t* base, uint32_t i)
{
    return reinterpret_cast<pgl_device_spatial_stats*>(
        base + i * spatialStatsBytes());
}

inline pgl_device_chi_square_stats* chiSquareStatsAt(uint8_t* base, uint32_t i)
{
    return reinterpret_cast<pgl_device_chi_square_stats*>(
        base + i * chiSquareStatsBytes());
}

inline pgl_device_chi_square_lobe_stats* chiSquareLobeStatsOf(pgl_device_chi_square_stats* s)
{
    return reinterpret_cast<pgl_device_chi_square_lobe_stats*>(s + 1);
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

/// Flatten a CPU `openpgl::SampleStatistics` instance into the device's
/// `pgl_device_spatial_stats` record. All fields are bit-equivalent —
/// the CPU `sampleVariance` field already stores the "sum of squared
/// deviations" (not divided by numSamples), which matches the wire
/// format's `sample_variance` semantics.
template <typename TSampleStats>
inline void writeSpatialStats(const TSampleStats& s, pgl_device_spatial_stats* out)
{
    out->mean[0] = s.mean.x;
    out->mean[1] = s.mean.y;
    out->mean[2] = s.mean.z;
    out->sample_variance[0] = s.sampleVariance.x;
    out->sample_variance[1] = s.sampleVariance.y;
    out->sample_variance[2] = s.sampleVariance.z;
    out->bounds_min[0] = s.sampleBounds.lower.x;
    out->bounds_min[1] = s.sampleBounds.lower.y;
    out->bounds_min[2] = s.sampleBounds.lower.z;
    out->bounds_max[0] = s.sampleBounds.upper.x;
    out->bounds_max[1] = s.sampleBounds.upper.y;
    out->bounds_max[2] = s.sampleBounds.upper.z;
    out->num_samples = s.numSamples;
    out->pad[0] = out->pad[1] = out->pad[2] = 0u;
}

/// Flatten one CPU `ComponentSplitStatistics` instance (SoA per-lane
/// vectors) into the device's AoS `pgl_device_chi_square_stats` +
/// per-lobe stats array. Mirrors `writeSuffStats` structurally:
/// always writes `MaxComp` lobe entries; unused slots get zero
/// accumulators.
template <typename TSplitStats, int VecSize, int MaxComp>
inline void writeChiSquareStats(const TSplitStats& s,
                                pgl_device_chi_square_stats* outHeader)
{
    outHeader->num_components = uint32_t(s.numComponents);
    outHeader->pad[0] = outHeader->pad[1] = outHeader->pad[2] = 0u;

    pgl_device_chi_square_lobe_stats* lobes = chiSquareLobeStatsOf(outHeader);
    for (int k = 0; k < MaxComp; ++k) {
        lobes[k].chi_square_est = 0.f;
        lobes[k].split_mean[0] = 0.f;
        lobes[k].split_mean[1] = 0.f;
        lobes[k].split_covariance[0] = 0.f;
        lobes[k].split_covariance[1] = 0.f;
        lobes[k].split_covariance[2] = 0.f;
        lobes[k].num_samples = 0.f;
        lobes[k].sum_weights = 0.f;
        lobes[k].sum_assigned_samples = 0.f;
    }

    const int K = int(s.numComponents);
    for (int k = 0; k < K; ++k) {
        const int vec  = k / VecSize;
        const int lane = k % VecSize;
        lobes[k].chi_square_est        = s.chiSquareMCEstimates[vec][lane];
        lobes[k].split_mean[0]         = s.splitMeans[vec].x[lane];
        lobes[k].split_mean[1]         = s.splitMeans[vec].y[lane];
        lobes[k].split_covariance[0]   = s.splitWeightedSampleCovariances[vec].x[lane];
        lobes[k].split_covariance[1]   = s.splitWeightedSampleCovariances[vec].y[lane];
        lobes[k].split_covariance[2]   = s.splitWeightedSampleCovariances[vec].z[lane];
        lobes[k].num_samples           = s.numSamples[vec][lane];
        lobes[k].sum_weights           = s.sumWeights[vec][lane];
        lobes[k].sum_assigned_samples  = s.sumAssignedSamples[vec][lane];
    }
}

/// Flatten one CPU `SufficientStatistics` instance (SoA per-lane vectors)
/// into the device's AoS `pgl_device_pavmm_suff_stats` + lobe-stats array.
/// Always writes `MaxComp` lobe entries; unused slots get zero
/// accumulators (matches a freshly-cleared SufficientStatistics).
template <typename TSuffStats, int VecSize, int MaxComp>
inline void writeSuffStats(const TSuffStats& s,
                           pgl_device_pavmm_suff_stats* outHeader)
{
    outHeader->num_components       = uint32_t(s.numComponents);
    outHeader->normalized           = s.normalized ? 1u : 0u;
    outHeader->num_samples          = s.numSamples;
    outHeader->overall_num_samples  = s.overallNumSamples;
    outHeader->sum_weights          = s.sumWeights;
    outHeader->pad[0] = outHeader->pad[1] = outHeader->pad[2] = 0u;

    pgl_device_pavmm_lobe_stats* lobes = lobeStatsOf(outHeader);
    for (int k = 0; k < MaxComp; ++k) {
        lobes[k].sum_dir[0]  = 0.f;
        lobes[k].sum_dir[1]  = 0.f;
        lobes[k].sum_dir[2]  = 0.f;
        lobes[k].sum_weight  = 0.f;
    }

    const int K = int(s.numComponents);
    for (int k = 0; k < K; ++k) {
        const int vec  = k / VecSize;
        const int lane = k % VecSize;
        lobes[k].sum_dir[0]  = s.sumOfWeightedDirections[vec].x[lane];
        lobes[k].sum_dir[1]  = s.sumOfWeightedDirections[vec].y[lane];
        lobes[k].sum_dir[2]  = s.sumOfWeightedDirections[vec].z[lane];
        lobes[k].sum_weight  = s.sumOfWeightedStats[vec][lane];
    }
}

/// Flatten one of the two halves (surface or volume) of a Field into the
/// already-allocated buffer regions. `nodesOut` must point at room for
/// `field.getSpatialStructure().getNumNodes()` kd-tree nodes, `leafMetaOut`
/// at room for `field.getRegionStorage().size()` leaf-meta entries, and
/// `mixturesOut` at room for `field.getRegionStorage().size()` mixtures
/// (header + 32 lobes each). When `suffStatsOut` is non-null it must
/// have room for `field.getRegionStorage().size()` v1.1 suff-stats
/// records.
template <typename TField>
inline void writeFieldHalf(const TField& field,
                           pgl_device_kdtree_node* nodesOut,
                           pgl_device_leaf_meta*   leafMetaOut,
                           uint8_t*                mixturesOut,
                           uint8_t*                suffStatsOut = nullptr,
                           uint8_t*                spatialStatsOut = nullptr,
                           uint8_t*                chiSquareStatsOut = nullptr)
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

        if (suffStatsOut) {
            /* trainingStatistics is the ASMF Statistics wrapper; we
             * persist its EM sufficientStatistics. Chi-square split
             * stats are explicitly NOT persisted here — they're a
             * separate machine that the M9.4 work will wire up. */
            constexpr int kVecSize =
                std::remove_reference<decltype(r.distribution)>::type::VectorSize;
            constexpr int kMaxComp =
                std::remove_reference<decltype(r.distribution)>::type::MaxComponents;
            writeSuffStats<decltype(r.trainingStatistics.sufficientStatistics),
                           kVecSize, kMaxComp>(
                r.trainingStatistics.sufficientStatistics,
                suffStatsAt(suffStatsOut, uint32_t(i)));
        }

        if (spatialStatsOut) {
            writeSpatialStats(r.sampleStatistics,
                              spatialStatsAt(spatialStatsOut, uint32_t(i)));
        }

        if (chiSquareStatsOut) {
            constexpr int kVecSize =
                std::remove_reference<decltype(r.distribution)>::type::VectorSize;
            constexpr int kMaxComp =
                std::remove_reference<decltype(r.distribution)>::type::MaxComponents;
            writeChiSquareStats<decltype(r.trainingStatistics.splittingStatistics),
                                kVecSize, kMaxComp>(
                r.trainingStatistics.splittingStatistics,
                chiSquareStatsAt(chiSquareStatsOut, uint32_t(i)));
        }
    }
}

/// Compute the byte size a snapshot would take for a SurfaceVolumeField that
/// has `surface` and `volume` member fields. `include_suff_stats` selects
/// the v1 vs v1.1 layout — must match what the writer will use.
template <typename TField>
inline size_t snapshotSize(const TField& surface, const TField& volume,
                           bool include_suff_stats = false)
{
    const Layout L = computeLayout(
        uint32_t(surface.getSpatialStructure().getNumNodes()),
        uint32_t(volume.getSpatialStructure().getNumNodes()),
        uint32_t(surface.getRegionStorage().size()),
        uint32_t(volume.getRegionStorage().size()),
        include_suff_stats);
    return L.total_size;
}

/* ====================================================================== */
/*  Readers: inverse of the above writers, for Field::AdoptDeviceTrainedState. */
/* ====================================================================== */

/// Read one AoS lobe-stats record into the CPU SoA `SufficientStatistics`.
/// Inverse of `writeSuffStats`.
template <typename TSuffStats, int VecSize, int MaxComp>
inline void readSuffStats(const pgl_device_pavmm_suff_stats* inHeader,
                          TSuffStats& s)
{
    s.numComponents = inHeader->num_components;
    s.numSamples = inHeader->num_samples;
    s.overallNumSamples = inHeader->overall_num_samples;
    s.sumWeights = inHeader->sum_weights;
    s.normalized = (inHeader->normalized != 0u);

    /* Zero everything first so unused-slot SoA lanes are clean. */
    const int kNumVectors = (MaxComp + (VecSize - 1)) / VecSize;
    for (int i = 0; i < kNumVectors; ++i) {
        for (int j = 0; j < VecSize; ++j) {
            s.sumOfWeightedDirections[i].x[j] = 0.f;
            s.sumOfWeightedDirections[i].y[j] = 0.f;
            s.sumOfWeightedDirections[i].z[j] = 0.f;
            s.sumOfWeightedStats[i][j] = 0.f;
            s.sumOfDistanceWeightes[i][j] = 0.f;
        }
    }

    const pgl_device_pavmm_lobe_stats* lobes = lobeStatsOf(
        const_cast<pgl_device_pavmm_suff_stats*>(inHeader));
    for (uint32_t k = 0; k < inHeader->num_components; ++k) {
        const int vec  = k / VecSize;
        const int lane = k % VecSize;
        s.sumOfWeightedDirections[vec].x[lane] = lobes[k].sum_dir[0];
        s.sumOfWeightedDirections[vec].y[lane] = lobes[k].sum_dir[1];
        s.sumOfWeightedDirections[vec].z[lane] = lobes[k].sum_dir[2];
        s.sumOfWeightedStats[vec][lane] = lobes[k].sum_weight;
    }
}

/// Inverse of `writeChiSquareStats`. Writes back into the CPU SoA
/// `ComponentSplitStatistics`.
template <typename TSplitStats, int VecSize, int MaxComp>
inline void readChiSquareStats(const pgl_device_chi_square_stats* inHeader,
                               TSplitStats& s)
{
    s.numComponents = inHeader->num_components;

    const int kNumVectors = (MaxComp + (VecSize - 1)) / VecSize;
    for (int i = 0; i < kNumVectors; ++i) {
        for (int j = 0; j < VecSize; ++j) {
            s.chiSquareMCEstimates[i][j] = 0.f;
            s.splitMeans[i].x[j] = 0.f;
            s.splitMeans[i].y[j] = 0.f;
            s.splitWeightedSampleCovariances[i].x[j] = 0.f;
            s.splitWeightedSampleCovariances[i].y[j] = 0.f;
            s.splitWeightedSampleCovariances[i].z[j] = 0.f;
            s.numSamples[i][j] = 0.f;
            s.sumWeights[i][j] = 0.f;
            s.sumAssignedSamples[i][j] = 0.f;
        }
    }

    const pgl_device_chi_square_lobe_stats* lobes = chiSquareLobeStatsOf(
        const_cast<pgl_device_chi_square_stats*>(inHeader));
    for (uint32_t k = 0; k < inHeader->num_components; ++k) {
        const int vec  = k / VecSize;
        const int lane = k % VecSize;
        s.chiSquareMCEstimates[vec][lane] = lobes[k].chi_square_est;
        s.splitMeans[vec].x[lane] = lobes[k].split_mean[0];
        s.splitMeans[vec].y[lane] = lobes[k].split_mean[1];
        s.splitWeightedSampleCovariances[vec].x[lane] = lobes[k].split_covariance[0];
        s.splitWeightedSampleCovariances[vec].y[lane] = lobes[k].split_covariance[1];
        s.splitWeightedSampleCovariances[vec].z[lane] = lobes[k].split_covariance[2];
        s.numSamples[vec][lane] = lobes[k].num_samples;
        s.sumWeights[vec][lane] = lobes[k].sum_weights;
        s.sumAssignedSamples[vec][lane] = lobes[k].sum_assigned_samples;
    }
}

/// Inverse of `writeSpatialStats`. Writes back into the CPU
/// `SampleStatistics`.
template <typename TSampleStats>
inline void readSpatialStats(const pgl_device_spatial_stats* in,
                             TSampleStats& s)
{
    s.mean.x = in->mean[0];
    s.mean.y = in->mean[1];
    s.mean.z = in->mean[2];
    s.sampleVariance.x = in->sample_variance[0];
    s.sampleVariance.y = in->sample_variance[1];
    s.sampleVariance.z = in->sample_variance[2];
    s.sampleBounds.lower.x = in->bounds_min[0];
    s.sampleBounds.lower.y = in->bounds_min[1];
    s.sampleBounds.lower.z = in->bounds_min[2];
    s.sampleBounds.upper.x = in->bounds_max[0];
    s.sampleBounds.upper.y = in->bounds_max[1];
    s.sampleBounds.upper.z = in->bounds_max[2];
    s.numSamples = in->num_samples;
}

/// Inverse of `writeMixture`: write AoS lobes from the snapshot back
/// into the CPU SoA PAVMM mixture. Preserves the live mixture's
/// `_pivotPosition` (lives in leaf_meta on the wire format) and
/// `_distances` if the snapshot has parallax enabled.
template <int VecSize, int MaxComp, bool UseParallax>
inline void readMixture(
    const pgl_device_pavmm_mixture* inHeader,
    ParallaxAwareVonMisesFisherMixture<VecSize, MaxComp, UseParallax>& d)
{
    d._numComponents = size_t(inHeader->num_components);

    /* Zero out everything to clean unused SoA lanes. */
    const int kNumVectors = (MaxComp + (VecSize - 1)) / VecSize;
    for (int i = 0; i < kNumVectors; ++i) {
        for (int j = 0; j < VecSize; ++j) {
            d._weights[i][j] = 0.f;
            d._kappas[i][j] = 0.f;
            d._meanDirections[i].x[j] = 0.f;
            d._meanDirections[i].y[j] = 0.f;
            d._meanDirections[i].z[j] = 1.f;
            d._normalizations[i][j] = 1.f / (4.f * 3.14159265358979323846f);
            d._eMinus2Kappa[i][j] = 1.f;
            d._meanCosines[i][j] = 0.f;
            d._distances[i][j] = 0.f;
        }
    }

    const pgl_device_pavmm_lobe* lobes = lobesOf(
        const_cast<pgl_device_pavmm_mixture*>(inHeader));
    for (int k = 0; k < int(inHeader->num_components); ++k) {
        const int vec  = k / VecSize;
        const int lane = k % VecSize;
        d._weights[vec][lane] = lobes[k].weight;
        d._kappas[vec][lane] = lobes[k].kappa;
        d._meanDirections[vec].x[lane] = lobes[k].mean_direction[0];
        d._meanDirections[vec].y[lane] = lobes[k].mean_direction[1];
        d._meanDirections[vec].z[lane] = lobes[k].mean_direction[2];
        d._normalizations[vec][lane] = lobes[k].normalization;
        d._eMinus2Kappa[vec][lane] = lobes[k].e_minus_2_kappa;
        d._meanCosines[vec][lane] = lobes[k].mean_cosine;
        if (UseParallax) {
            d._distances[vec][lane] = lobes[k].distance;
        }
    }
}

/// Read one half (surface or volume) of a v1.2 snapshot back into the
/// live `Field`'s region storage. Assumes the buffer's leaf count
/// matches the field's current leaf count (tree-mutation support is
/// a future addition); returns false if they differ.
template <typename TField>
inline bool readFieldHalf(TField& field,
                          const pgl_device_field_header* hdr,
                          const uint8_t* buffer,
                          uint32_t numLeavesInBuf,
                          uint32_t offsetLeafMeta,
                          uint32_t offsetMixtures,
                          uint32_t offsetSuffStats,
                          uint32_t offsetSpatialStats,
                          uint32_t offsetChiSquareStats)
{
    auto& regions = field.getRegionStorage();
    if (regions.size() != size_t(numLeavesInBuf)) {
        return false;
    }
    if (numLeavesInBuf == 0u) return true;

    using RegionType = typename TField::RegionType;
    using DirectionalDistribution = typename TField::DirectionalDistribution;

    const pgl_device_leaf_meta* metas = reinterpret_cast<const pgl_device_leaf_meta*>(
        buffer + offsetLeafMeta);
    const uint8_t* mixtures_base = buffer + offsetMixtures;

    for (uint32_t i = 0; i < numLeavesInBuf; ++i) {
        /* Adopt leaf-meta. */
        auto& r = const_cast<RegionType&>(regions[i].first);
        r.valid = (metas[i].flags & PGL_DEVICE_LEAF_FLAG_READY) != 0u;

        /* Adopt mixture. */
        const pgl_device_pavmm_mixture* mix = reinterpret_cast<const pgl_device_pavmm_mixture*>(
            mixtures_base + i * pavmmMixtureBytes());
        readMixture<DirectionalDistribution::VectorSize,
                    DirectionalDistribution::MaxComponents,
                    DirectionalDistribution::ParallaxCompensation>(mix, r.distribution);
        /* Restore pivot from leaf_meta. */
        r.distribution._pivotPosition.x = metas[i].pivot_position[0];
        r.distribution._pivotPosition.y = metas[i].pivot_position[1];
        r.distribution._pivotPosition.z = metas[i].pivot_position[2];

        /* Adopt trainer-state sections only if the buffer carries them. */
        if (offsetSuffStats != 0u) {
            const pgl_device_pavmm_suff_stats* suff =
                reinterpret_cast<const pgl_device_pavmm_suff_stats*>(
                    buffer + offsetSuffStats + i * pavmmSuffStatsBytes());
            readSuffStats<decltype(r.trainingStatistics.sufficientStatistics),
                          DirectionalDistribution::VectorSize,
                          DirectionalDistribution::MaxComponents>(
                suff, r.trainingStatistics.sufficientStatistics);
        }
        if (offsetSpatialStats != 0u) {
            const pgl_device_spatial_stats* sp =
                reinterpret_cast<const pgl_device_spatial_stats*>(
                    buffer + offsetSpatialStats + i * spatialStatsBytes());
            readSpatialStats(sp, r.sampleStatistics);
        }
        if (offsetChiSquareStats != 0u) {
            const pgl_device_chi_square_stats* chi =
                reinterpret_cast<const pgl_device_chi_square_stats*>(
                    buffer + offsetChiSquareStats + i * chiSquareStatsBytes());
            readChiSquareStats<decltype(r.trainingStatistics.splittingStatistics),
                               DirectionalDistribution::VectorSize,
                               DirectionalDistribution::MaxComponents>(
                chi, r.trainingStatistics.splittingStatistics);
        }
    }
    return true;
}

/// Read a full v1.2 snapshot back into a SurfaceVolumeField. Returns
/// true on success, false if the buffer leaf counts don't match the
/// field (tree mutation handling is a follow-up).
template <typename TField>
inline bool adoptDeviceTrainedState(TField& surface,
                                    TField& volume,
                                    const void* buffer,
                                    size_t bufferSize)
{
    if (!buffer || bufferSize < sizeof(pgl_device_field_header)) return false;
    const pgl_device_field_header* hdr =
        reinterpret_cast<const pgl_device_field_header*>(buffer);
    if (hdr->magic != PGL_DEVICE_FORMAT_MAGIC ||
        hdr->version != PGL_DEVICE_FORMAT_VERSION) {
        return false;
    }
    if (bufferSize < hdr->total_size) return false;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(buffer);

    if (!readFieldHalf(surface, hdr, base,
                       hdr->num_surface_leaves,
                       hdr->offset_surface_leaf_meta,
                       hdr->offset_surface_mixtures,
                       hdr->offset_surface_suff_stats,
                       hdr->offset_surface_spatial_stats,
                       hdr->offset_surface_chi_square_stats)) {
        return false;
    }
    if (!readFieldHalf(volume, hdr, base,
                       hdr->num_volume_leaves,
                       hdr->offset_volume_leaf_meta,
                       hdr->offset_volume_mixtures,
                       hdr->offset_volume_suff_stats,
                       hdr->offset_volume_spatial_stats,
                       hdr->offset_volume_chi_square_stats)) {
        return false;
    }
    return true;
}

/// Top-level entry. Writes a full snapshot for a SurfaceVolumeField into
/// `buffer`. Returns the number of bytes written, or 0 on error
/// (insufficient buffer size, etc). When `include_suff_stats` is true,
/// emits the v1.1 trailing per-leaf sufficient-statistics sections so
/// the device trainer can pick them up as MAP prior input.
template <typename TField, bool UseParallax>
inline size_t writeSnapshot(const TField& surface,
                            const TField& volume,
                            void* buffer,
                            size_t bufferSize,
                            bool include_suff_stats = false)
{
    if (!buffer)
        return 0;

    const Layout L = computeLayout(
        uint32_t(surface.getSpatialStructure().getNumNodes()),
        uint32_t(volume.getSpatialStructure().getNumNodes()),
        uint32_t(surface.getRegionStorage().size()),
        uint32_t(volume.getRegionStorage().size()),
        include_suff_stats);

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

    /* v1.1 / v1.2: zero when omitted so v1.x consumers know to fall
     * back to cleared trainer-state per leaf. */
    hdr->offset_surface_suff_stats        = L.offset_surface_suff_stats;
    hdr->offset_volume_suff_stats         = L.offset_volume_suff_stats;
    hdr->offset_surface_spatial_stats     = L.offset_surface_spatial_stats;
    hdr->offset_volume_spatial_stats      = L.offset_volume_spatial_stats;
    hdr->offset_surface_chi_square_stats  = L.offset_surface_chi_square_stats;
    hdr->offset_volume_chi_square_stats   = L.offset_volume_chi_square_stats;

    uint8_t* base = reinterpret_cast<uint8_t*>(buffer);
    writeFieldHalf(
        surface,
        reinterpret_cast<pgl_device_kdtree_node*>(base + L.offset_surface_kdtree_nodes),
        reinterpret_cast<pgl_device_leaf_meta*>  (base + L.offset_surface_leaf_meta),
        base + L.offset_surface_mixtures,
        include_suff_stats ? (base + L.offset_surface_suff_stats) : nullptr,
        include_suff_stats ? (base + L.offset_surface_spatial_stats) : nullptr,
        include_suff_stats ? (base + L.offset_surface_chi_square_stats) : nullptr);
    writeFieldHalf(
        volume,
        reinterpret_cast<pgl_device_kdtree_node*>(base + L.offset_volume_kdtree_nodes),
        reinterpret_cast<pgl_device_leaf_meta*>  (base + L.offset_volume_leaf_meta),
        base + L.offset_volume_mixtures,
        include_suff_stats ? (base + L.offset_volume_suff_stats) : nullptr,
        include_suff_stats ? (base + L.offset_volume_spatial_stats) : nullptr,
        include_suff_stats ? (base + L.offset_volume_chi_square_stats) : nullptr);

    return L.total_size;
}

}  // namespace device_snapshot
}  // namespace openpgl
