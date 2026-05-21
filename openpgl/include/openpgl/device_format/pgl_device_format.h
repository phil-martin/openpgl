// Copyright 2026 (additions for the device-format proposal).
// SPDX-License-Identifier: Apache-2.0
//
// Wire format for an OpenPGL Field that has been snapshotted for consumption
// by a device-side (CUDA / OptiX / HIP / Metal / SYCL) sampler.
//
// This header is C99-compatible and contains only POD structs, fixed-width
// integer types, and #define constants. It is intentionally usable from
// CUDA/HIP/Metal kernels: do not pull in <vector>, <string>, or any other
// C++ standard library here.
//
// See docs/02-wire-format.md in the project tree for the prose spec.

#ifndef OPENPGL_DEVICE_FORMAT_H
#define OPENPGL_DEVICE_FORMAT_H

#if defined(__cplusplus)
#include <cstdint>
#else
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------------- */
/* Constants                                                              */
/* ---------------------------------------------------------------------- */

/** Header magic: little-endian 'PGLF'. */
#define PGL_DEVICE_FORMAT_MAGIC      ((uint32_t)0x464C4750u)

/** Current wire-format version.
 *
 *  v1 carried tree + leaf-meta + mixtures only.
 *  v1.1 (still wire-version 1, additive — same magic, same version):
 *       optionally appends a per-leaf sufficient-statistics section
 *       per field half (surface, volume). Discoverable via
 *       `offset_surface_suff_stats` / `offset_volume_suff_stats`
 *       in the header's previously-reserved slots; these are zero
 *       on v1 writers, non-zero on v1.1 writers.
 *
 *  Both producers and consumers can stay on the wire-version 1
 *  number: existing v1 readers (the M2 query sampler) walk the
 *  v1 sections only and ignore the trailing v1.1 sections. v1.1
 *  readers gate on the new offsets being non-zero before touching
 *  the new sections.
 *
 *  We will bump to 2 only when something *non-additive* changes
 *  (e.g. a kd-node packing change, a new directional distribution
 *  family). */
#define PGL_DEVICE_FORMAT_VERSION    ((uint32_t)1u)

/** Matches OpenPGL 0.6.0's PAVMM instantiation (`MaxComponents=32`). */
#define PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS 32

/** Section alignment, in bytes. All section offsets are multiples of this. */
#define PGL_DEVICE_FORMAT_SECTION_ALIGN 16u

/** Distribution-type tag values. Mirror `PGL_DIRECTIONAL_DISTRIBUTION_TYPE`
 *  in `openpgl/types.h` so that a wire-format consumer can fall back to the
 *  same enum on the host. */
enum
{
    PGL_DEVICE_DISTRIBUTION_PARALLAX_AWARE_VMM = 0,
    PGL_DEVICE_DISTRIBUTION_QUADTREE           = 1,
    PGL_DEVICE_DISTRIBUTION_VMM                = 2
};

/** Header-level feature flags. */
enum
{
    /** Per-lobe parallax distances are valid; consumers should apply
     *  parallax shift on query. Cleared for plain VMM. */
    PGL_DEVICE_FORMAT_FLAG_PARALLAX_COMPENSATION = 1u << 0
};

/** Leaf-level flags. */
enum
{
    /** The leaf's mixture has been fit at least once and is safe to sample
     *  from. Consumers must skip leaves where this bit is clear and fall
     *  back to non-guided sampling. */
    PGL_DEVICE_LEAF_FLAG_READY = 1u << 0
};

/* ---------------------------------------------------------------------- */
/* Header (128 bytes, 16-byte aligned)                                    */
/* ---------------------------------------------------------------------- */

/**
 * Buffer layout:
 *   [0]                              pgl_device_field_header
 *   [offset_surface_kdtree_nodes]    pgl_device_kdtree_node[num_surface_kdtree_nodes]
 *   [offset_volume_kdtree_nodes]     pgl_device_kdtree_node[num_volume_kdtree_nodes]
 *   [offset_surface_leaf_meta]       pgl_device_leaf_meta[num_surface_leaves]
 *   [offset_volume_leaf_meta]        pgl_device_leaf_meta[num_volume_leaves]
 *   [offset_surface_mixtures]        pgl_device_pavmm_mixture[num_surface_leaves]
 *   [offset_volume_mixtures]         pgl_device_pavmm_mixture[num_volume_leaves]
 *
 * Sections are independently zero-padded to 16-byte alignment. Section
 * offsets are encoded as byte offsets from the start of the buffer.
 *
 * For OpenPGL 0.6.0 the surface and volume kd-trees have independent
 * topologies — a leaf index in the surface kd-tree is unrelated to the
 * leaf index in the volume kd-tree.
 */
typedef struct pgl_device_field_header
{
    uint32_t magic;
    uint32_t version;
    uint32_t distribution_type;
    uint32_t max_components;

    uint32_t num_surface_kdtree_nodes;
    uint32_t num_volume_kdtree_nodes;
    uint32_t num_surface_leaves;
    uint32_t num_volume_leaves;

    uint32_t flags;
    uint32_t pad0[3];

    float    scene_bound_min[3];
    uint32_t pad1;
    float    scene_bound_max[3];
    uint32_t pad2;

    uint32_t offset_surface_kdtree_nodes;
    uint32_t offset_volume_kdtree_nodes;
    uint32_t offset_surface_leaf_meta;
    uint32_t offset_volume_leaf_meta;

    uint32_t offset_surface_mixtures;
    uint32_t offset_volume_mixtures;
    uint32_t total_size;
    uint32_t pad3;

    /** v1.1 additive section offsets. Zero on v1 writers (the original
     *  query-only snapshot); non-zero on the device trainer's writer.
     *  Each points at a `pgl_device_pavmm_suff_stats` array sized by
     *  `num_*_leaves` (so leaf index i in either tree maps to the
     *  matching record at the corresponding section). The trainer
     *  uses these to checkpoint per-leaf MAP-prior state across
     *  training iterations. */
    uint32_t offset_surface_suff_stats;
    uint32_t offset_volume_suff_stats;

    /** v1.1 spatial-statistics sections. Zero when the writer was a
     *  v1 (query-only) snapshot; non-zero on the device trainer's
     *  writer. Mirrors CPU `Region::sampleStatistics` — running
     *  spatial mean/variance/bounds/numSamples per leaf, used by the
     *  decide-to-split logic to choose the split axis and detect
     *  when a leaf has accumulated enough samples to subdivide. */
    uint32_t offset_surface_spatial_stats;
    uint32_t offset_volume_spatial_stats;

    /** v1.2 chi-square mixture-split sections. Per-leaf accumulators
     *  used by the M9.4 ASMF port to drive lobe-level split decisions.
     *  Mirrors CPU `Region::trainingStatistics.splittingStatistics`.
     *  Zero on v1 / v1.1 writers; non-zero only when the device
     *  trainer requests chi-square persistence. Header grows from
     *  128 → 144 bytes (the v1.x fields stay at their original
     *  offsets, so v1 and v1.1 consumers walk the buffer identically). */
    uint32_t offset_surface_chi_square_stats;
    uint32_t offset_volume_chi_square_stats;

    uint32_t reserved[2];
} pgl_device_field_header;

/* ---------------------------------------------------------------------- */
/* Per-section structs                                                    */
/* ---------------------------------------------------------------------- */

/**
 * Bit-identical layout to `openpgl::KDNode`.
 *
 *   Top 2 bits of split_dim_and_node_idx: 0=splitX, 1=splitY, 2=splitZ, 3=leaf.
 *   Bottom 30 bits: for inner nodes, left-child index into the kd-tree
 *                   node array (right child = left + 1);
 *                   for leaves, data index into the matching
 *                   `*_leaf_meta` array.
 */
typedef struct pgl_device_kdtree_node
{
    float    split_position;
    uint32_t split_dim_and_node_idx;
} pgl_device_kdtree_node;

/**
 * Per-leaf metadata. Mirrors the data a CPU traverser needs after the
 * kd-tree descent has identified the leaf.
 *
 *   mixture_index: redundant with the leaf index (always equal to it for
 *                  v1) but kept as a stable field for future remapping.
 *   sample_count:  number of samples assigned to this leaf at the time
 *                  the snapshot was taken.
 *   flags:         see PGL_DEVICE_LEAF_FLAG_*.
 *   pivot_position: PAVMM `_pivotPosition`, duplicated here so the
 *                   sampler doesn't have to touch the mixture page just
 *                   to apply parallax shift.
 */
typedef struct pgl_device_leaf_meta
{
    uint32_t mixture_index;
    uint32_t sample_count;
    uint32_t flags;
    uint32_t pad0;
    float    pivot_position[3];
    uint32_t pad1;
} pgl_device_leaf_meta;

/**
 * One PAVMM lobe (40 bytes). Lobes are stored AoS on the device so the
 * sampler can iterate them with a simple linear loop. The CPU-side SoA
 * `embree::vfloat<VecSize>` blocks are flattened during serialization.
 *
 *   distance: per-lobe parallax distance. Zero means "no parallax
 *             contribution from this lobe" (matches OpenPGL's convention
 *             where `_distances[k] == 0` disables the parallax shift for
 *             that component). The CPU `performRelativeParallaxShift`
 *             uses `_distances > 0` as the gating predicate.
 */
typedef struct pgl_device_pavmm_lobe
{
    float weight;
    float kappa;
    float mean_direction[3];
    float normalization;
    float e_minus_2_kappa;
    float mean_cosine;
    float distance;
    /** Reserved for future per-lobe attributes (e.g. a per-lobe flag word
     *  for stochastic gating). Set to 0 by v1 writers and ignored by v1
     *  readers. */
    uint32_t reserved;
} pgl_device_pavmm_lobe;

/**
 * Mixture header plus inline lobes. The lobe array immediately follows
 * this struct and is always full-sized (`max_components` lobes); unused
 * slots have weight=0 and may be skipped by the sampler.
 *
 * Total bytes per mixture in the v1 / PAVMM case:
 *   sizeof(pgl_device_pavmm_mixture) + 32 * sizeof(pgl_device_pavmm_lobe)
 *   = 16 + 32 * 40 = 1296 bytes.
 */
typedef struct pgl_device_pavmm_mixture
{
    uint32_t num_components;
    uint32_t pad[3];
    /* pgl_device_pavmm_lobe lobes[max_components]; */
} pgl_device_pavmm_mixture;

/**
 * Per-lobe sufficient-statistics accumulator (16 bytes). One per active
 * lobe; flattened from the CPU
 * `SufficientStatistics::sumOfWeightedDirections[k]` /
 * `sumOfWeightedStats[k]` SoA arrays into AoS for device consumption,
 * the same way mixture lobes are flattened.
 *
 *   sum_dir:    `sumOfWeightedDirections[k]` (running sum of
 *               `softAssign[k] * sample.weight * sample.direction`)
 *   sum_weight: `sumOfWeightedStats[k]`      (running sum of
 *               `softAssign[k] * sample.weight`)
 *
 * Both are post-normalization values (CPU calls
 * `SufficientStatistics::normalize(numSamples)` at end of an EM E-step;
 * we serialize after that normalization runs).
 */
typedef struct pgl_device_pavmm_lobe_stats
{
    float sum_dir[3];
    float sum_weight;
} pgl_device_pavmm_lobe_stats;

/**
 * Per-leaf sufficient-statistics header (32 bytes) plus inline per-lobe
 * accumulators. Layout exactly mirrors `pgl_device_pavmm_mixture`:
 *
 *   [pgl_device_pavmm_suff_stats]
 *   [pgl_device_pavmm_lobe_stats[max_components]]
 *
 * Total bytes per leaf in the v1.1 / PAVMM case:
 *   sizeof(pgl_device_pavmm_suff_stats) + 32 * sizeof(pgl_device_pavmm_lobe_stats)
 *   = 32 + 32 * 16 = 544 bytes.
 *
 * Fields mirror the CPU `SufficientStatistics`:
 *   num_components:       same as the corresponding mixture's num_components
 *                         (kept here too so a stale stats section can be
 *                         detected if the mixture grew via a split).
 *   normalized:           0/1 — was `normalize()` called since the last
 *                         `clear()`? CPU consumers gate normalize-vs-raw
 *                         arithmetic on this. Serialized state from the
 *                         CPU trainer is always `normalized = 1`.
 *   num_samples:          count of samples that fed the most recent
 *                         `clear+E-step+normalize` cycle (a float per CPU).
 *   overall_num_samples:  cumulative count across all prior iterations'
 *                         `previousStats += currentStats` accumulations.
 *                         M-step uses this for the mean-cosine prior's
 *                         `partialNumSamples = vmm._weights[k] * overall`.
 *   sum_weights:          `reduce_add(sumOfWeightedStats)` after the most
 *                         recent normalize step.
 */
typedef struct pgl_device_pavmm_suff_stats
{
    uint32_t num_components;
    uint32_t normalized;
    float    num_samples;
    float    overall_num_samples;
    float    sum_weights;
    uint32_t pad[3];
    /* pgl_device_pavmm_lobe_stats lobes[max_components]; */
} pgl_device_pavmm_suff_stats;

/**
 * Per-leaf spatial-statistics record (64 bytes). One per leaf in the
 * matching field half. Mirrors the CPU `openpgl::SampleStatistics`
 * struct that lives in `Region::sampleStatistics`:
 *
 *   mean:             running mean of sample positions (Welford / online
 *                     formulation on CPU; the on-device merger uses the
 *                     parallel-variance combine form).
 *   sample_variance:  sum-of-squared-deviations (not divided by
 *                     numSamples!) — same convention as CPU's
 *                     `SampleStatistics::sampleVariance`. The true
 *                     variance is `sample_variance / num_samples`.
 *   bounds_min/max:   AABB of the sample positions seen so far.
 *   num_samples:      cumulative sample count (a float on CPU so the
 *                     decay-on-split machinery doesn't lose precision).
 *
 * Used together with the wire-format mixtures + suff-stats by the
 * device trainer's decide-to-split pass:
 *   - splits when `num_samples + new_iter_samples > maxSamples`
 *   - axis = argmax of the (sample_variance / num_samples) vector
 *   - split position = mean[axis]
 *   - post-split, both sides get their stats merged with the per-iter
 *     contribution and decayed (CPU's split-with-decay routine).
 */
typedef struct pgl_device_spatial_stats
{
    float mean[3];
    float sample_variance[3];
    float bounds_min[3];
    float bounds_max[3];
    float num_samples;
    uint32_t pad[3];
} pgl_device_spatial_stats;

/**
 * Per-lobe chi-square accumulator record (40 bytes). One per active
 * lobe per leaf. Mirrors the per-lane projection of the CPU
 * `ComponentSplitStatistics` SoA arrays
 * (`chiSquareMCEstimates`, `splitMeans`,
 *  `splitWeightedSampleCovariances`, `numSamples`, `sumWeights`,
 *  `sumAssignedSamples`) for a single component.
 *
 * The ASMF (chi-square) driver uses these to identify lobes that
 * are poorly fitting the underlying distribution (`chi_square_est`
 * above the splitting threshold) and to compute the eigen-direction
 * along which to split them (via the covariance matrix).
 *
 *   chi_square_est:        running Monte Carlo estimate of the lobe's
 *                          chi-square divergence from the empirical
 *                          per-sample distribution. CPU updates this
 *                          via an incremental mean
 *                          (mc += (sample_chi - mc) / num_samples).
 *   split_mean[2]:         per-lobe 2D mean in the lobe's local
 *                          tangent-plane frame (zero with
 *                          OPENPGL_ZERO_MEAN — the CPU's default).
 *   split_covariance[3]:   symmetric 2x2 covariance matrix stored as
 *                          (xx, yy, xy). Eigen-decomposed at split
 *                          time to pick the split direction.
 *   num_samples:           count of samples that contributed (a float
 *                          per CPU's incremental-mean math).
 *   sum_weights:           sum of (softAssign * sample.weight) over
 *                          contributing samples; the normaliser for
 *                          the covariance accumulators.
 *   sum_assigned_samples:  sum of softAssign for this lobe across
 *                          samples — used by SplitComponent's "is
 *                          there enough mass to safely split" check.
 */
typedef struct pgl_device_chi_square_lobe_stats
{
    float chi_square_est;
    float split_mean[2];
    float split_covariance[3];
    float num_samples;
    float sum_weights;
    float sum_assigned_samples;
    uint32_t pad;  /* align record to 40 bytes (matches PAVMM lobe) */
} pgl_device_chi_square_lobe_stats;

/**
 * Per-leaf chi-square stats header (16 bytes) + inline per-lobe
 * accumulators.
 *
 * Total bytes per leaf: 16 + 32 * 40 = 1296 bytes (matches PAVMM
 * mixture record size by coincidence — different content, same
 * allocation footprint).
 *
 *   num_components: same as the corresponding mixture's num_components
 *                   (kept here too so a stale stats section is
 *                   detectable).
 */
typedef struct pgl_device_chi_square_stats
{
    uint32_t num_components;
    uint32_t pad[3];
    /* pgl_device_chi_square_lobe_stats lobes[max_components]; */
} pgl_device_chi_square_stats;

/* ---------------------------------------------------------------------- */
/* Compile-time layout checks                                              */
/* ---------------------------------------------------------------------- */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
/* Header grew from 128 → 144 bytes when the v1.2 chi-square offsets
 * landed. v1.x field offsets are unchanged so consumers walk the
 * buffer identically; only the static_assert moves with the header
 * size. */
static_assert(sizeof(pgl_device_field_header) == 144,
              "pgl_device_field_header must be exactly 144 bytes");
static_assert(sizeof(pgl_device_kdtree_node) == 8,
              "pgl_device_kdtree_node must be exactly 8 bytes");
static_assert(sizeof(pgl_device_leaf_meta) == 32,
              "pgl_device_leaf_meta must be exactly 32 bytes");
static_assert(sizeof(pgl_device_pavmm_lobe) == 40,
              "pgl_device_pavmm_lobe must be exactly 40 bytes");
static_assert(sizeof(pgl_device_pavmm_mixture) == 16,
              "pgl_device_pavmm_mixture must be exactly 16 bytes");
static_assert(sizeof(pgl_device_pavmm_lobe_stats) == 16,
              "pgl_device_pavmm_lobe_stats must be exactly 16 bytes");
static_assert(sizeof(pgl_device_pavmm_suff_stats) == 32,
              "pgl_device_pavmm_suff_stats must be exactly 32 bytes");
static_assert(sizeof(pgl_device_spatial_stats) == 64,
              "pgl_device_spatial_stats must be exactly 64 bytes");
static_assert(sizeof(pgl_device_chi_square_lobe_stats) == 40,
              "pgl_device_chi_square_lobe_stats must be exactly 40 bytes");
static_assert(sizeof(pgl_device_chi_square_stats) == 16,
              "pgl_device_chi_square_stats must be exactly 16 bytes");
#endif

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* OPENPGL_DEVICE_FORMAT_H */
