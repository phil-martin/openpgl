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

/** Current wire-format version. Bump on any layout change. */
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

    uint32_t reserved[4];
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

/* ---------------------------------------------------------------------- */
/* Compile-time layout checks                                              */
/* ---------------------------------------------------------------------- */

#if defined(__cplusplus) && (__cplusplus >= 201103L)
static_assert(sizeof(pgl_device_field_header) == 128,
              "pgl_device_field_header must be exactly 128 bytes");
static_assert(sizeof(pgl_device_kdtree_node) == 8,
              "pgl_device_kdtree_node must be exactly 8 bytes");
static_assert(sizeof(pgl_device_leaf_meta) == 32,
              "pgl_device_leaf_meta must be exactly 32 bytes");
static_assert(sizeof(pgl_device_pavmm_lobe) == 40,
              "pgl_device_pavmm_lobe must be exactly 40 bytes");
static_assert(sizeof(pgl_device_pavmm_mixture) == 16,
              "pgl_device_pavmm_mixture must be exactly 16 bytes");
#endif

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* OPENPGL_DEVICE_FORMAT_H */
