// Copyright 2026 (additions for the device-trainer proposal).
// SPDX-License-Identifier: Apache-2.0
//
// Bridge between the read-only device snapshot format
// (`device_format/pgl_device_format.h`) and the trainer's per-leaf
// scalar types in `pgl_device_em.h`.
//
// The snapshot stores per-leaf PAVMM mixtures as a packed
// `pgl_device_pavmm_mixture` header + `max_components`
// `pgl_device_pavmm_lobe` entries. The trainer wants those lobes in
// the scalar `EmMixture` form so the EM kernels (CPU and device) can
// iterate them directly.
//
// These helpers do the cheap field-by-field copy in both directions:
//   snapshot bytes → EmMixture     (before per-leaf EM)
//   EmMixture     → snapshot bytes (after per-leaf EM, write back)
//
// The wire format's per-lobe `distance` (parallax) and `reserved`
// fields aren't part of `EmLobe`. Loaders ignore them; the writer
// preserves whatever was already at those byte offsets, so a round-
// trip is byte-stable for un-changed leaves.
//
// Header-only. C++14-compatible.

#ifndef OPENPGL_DEVICE_TRAIN_SNAPSHOT_H
#define OPENPGL_DEVICE_TRAIN_SNAPSHOT_H

#include "../device_format/pgl_device_format.h"
#include "../device_query/pgl_device_attrs.h"
#include "pgl_device_em.h"

#include <stdint.h>

namespace openpgl {
namespace device {
namespace train {

/* ---------------------------------------------------------------------- */
/* Internal: per-leaf mixture pointer math                                */
/* ---------------------------------------------------------------------- */

/**
 * Stride between consecutive `pgl_device_pavmm_mixture` records in the
 * snapshot's mixtures section. CPU writer lays them out as
 * `[mixture_header][lobe[0]...lobe[max_components-1]]` per leaf, all
 * padded so the next record starts at the same stride.
 *
 * For `max_components == 32` (the locked v1 value),
 *   stride = 16 + 32 * 40 = 1296 bytes.
 */
OPENPGL_DEVICE_INLINE uint32_t snapshot_mixture_stride(const pgl_device_field_header* hdr)
{
    return (uint32_t)sizeof(pgl_device_pavmm_mixture) +
           hdr->max_components * (uint32_t)sizeof(pgl_device_pavmm_lobe);
}

/// Mutable pointer to leaf `leaf_idx`'s mixture header. Caller picks the
/// section via `section_offset` (header's `offset_surface_mixtures` or
/// `offset_volume_mixtures`).
OPENPGL_DEVICE_INLINE pgl_device_pavmm_mixture* snapshot_mixture_at(
    const pgl_device_field_header* hdr,
    uint8_t* buffer,
    uint32_t section_offset,
    uint32_t leaf_idx)
{
    return reinterpret_cast<pgl_device_pavmm_mixture*>(
        buffer + section_offset + leaf_idx * snapshot_mixture_stride(hdr));
}

OPENPGL_DEVICE_INLINE const pgl_device_pavmm_mixture* snapshot_mixture_at(
    const pgl_device_field_header* hdr,
    const uint8_t* buffer,
    uint32_t section_offset,
    uint32_t leaf_idx)
{
    return reinterpret_cast<const pgl_device_pavmm_mixture*>(
        buffer + section_offset + leaf_idx * snapshot_mixture_stride(hdr));
}

/// Mutable pointer to the lobe array immediately following the mixture
/// header. Always `max_components` entries; the live count is
/// `mixture->num_components` (unused slots are weight=0 by convention).
OPENPGL_DEVICE_INLINE pgl_device_pavmm_lobe* snapshot_mixture_lobes(
    pgl_device_pavmm_mixture* mixture)
{
    return reinterpret_cast<pgl_device_pavmm_lobe*>(mixture + 1);
}

OPENPGL_DEVICE_INLINE const pgl_device_pavmm_lobe* snapshot_mixture_lobes(
    const pgl_device_pavmm_mixture* mixture)
{
    return reinterpret_cast<const pgl_device_pavmm_lobe*>(mixture + 1);
}

/* ---------------------------------------------------------------------- */
/* Per-leaf sufficient-stats pointer math (v1.1 sections)                 */
/* ---------------------------------------------------------------------- */

OPENPGL_DEVICE_INLINE uint32_t snapshot_suff_stats_stride(const pgl_device_field_header* hdr)
{
    return (uint32_t)sizeof(pgl_device_pavmm_suff_stats) +
           hdr->max_components * (uint32_t)sizeof(pgl_device_pavmm_lobe_stats);
}

OPENPGL_DEVICE_INLINE pgl_device_pavmm_suff_stats* snapshot_suff_stats_at(
    const pgl_device_field_header* hdr,
    uint8_t* buffer,
    uint32_t section_offset,
    uint32_t leaf_idx)
{
    return reinterpret_cast<pgl_device_pavmm_suff_stats*>(
        buffer + section_offset + leaf_idx * snapshot_suff_stats_stride(hdr));
}

OPENPGL_DEVICE_INLINE const pgl_device_pavmm_suff_stats* snapshot_suff_stats_at(
    const pgl_device_field_header* hdr,
    const uint8_t* buffer,
    uint32_t section_offset,
    uint32_t leaf_idx)
{
    return reinterpret_cast<const pgl_device_pavmm_suff_stats*>(
        buffer + section_offset + leaf_idx * snapshot_suff_stats_stride(hdr));
}

OPENPGL_DEVICE_INLINE pgl_device_pavmm_lobe_stats* snapshot_lobe_stats(
    pgl_device_pavmm_suff_stats* stats)
{
    return reinterpret_cast<pgl_device_pavmm_lobe_stats*>(stats + 1);
}

OPENPGL_DEVICE_INLINE const pgl_device_pavmm_lobe_stats* snapshot_lobe_stats(
    const pgl_device_pavmm_suff_stats* stats)
{
    return reinterpret_cast<const pgl_device_pavmm_lobe_stats*>(stats + 1);
}

/* ---------------------------------------------------------------------- */
/* Mixture load / store                                                   */
/* ---------------------------------------------------------------------- */

/**
 * Copy a leaf's PAVMM mixture from a device snapshot into an `EmMixture`.
 * Reads `num_components` lobes and zero-pads the remaining `EmLobe`
 * slots (defensive — the CPU writer already zero-fills unused slots,
 * but downstream code reads `M->num_components` so the contents past
 * that don't matter).
 *
 * Use `hdr->offset_surface_mixtures` for surface fields,
 * `hdr->offset_volume_mixtures` for volume.
 */
OPENPGL_DEVICE_INLINE void em_load_mixture(const pgl_device_field_header* hdr,
                                           const uint8_t* buffer,
                                           uint32_t section_offset,
                                           uint32_t leaf_idx,
                                           EmMixture* M)
{
    const pgl_device_pavmm_mixture* src =
        snapshot_mixture_at(hdr, buffer, section_offset, leaf_idx);
    const pgl_device_pavmm_lobe* lobes = snapshot_mixture_lobes(src);
    M->num_components = src->num_components;
    for (uint32_t k = 0; k < M->num_components; ++k) {
        M->lobes[k].weight = lobes[k].weight;
        M->lobes[k].kappa = lobes[k].kappa;
        M->lobes[k].mean_direction[0] = lobes[k].mean_direction[0];
        M->lobes[k].mean_direction[1] = lobes[k].mean_direction[1];
        M->lobes[k].mean_direction[2] = lobes[k].mean_direction[2];
        M->lobes[k].normalization = lobes[k].normalization;
        M->lobes[k].e_minus_2_kappa = lobes[k].e_minus_2_kappa;
        M->lobes[k].mean_cosine = lobes[k].mean_cosine;
    }
}

/**
 * Write a leaf's updated PAVMM mixture back into a device snapshot.
 * Preserves the wire format's per-lobe `distance` and `reserved`
 * fields — those are managed by separate (and presently CPU-side)
 * passes.
 *
 * Zero-clears the lobe slots past `M->num_components` so a stale
 * snapshot doesn't keep stale lobes visible to the device sampler.
 */
OPENPGL_DEVICE_INLINE void em_store_mixture(const pgl_device_field_header* hdr,
                                            uint8_t* buffer,
                                            uint32_t section_offset,
                                            uint32_t leaf_idx,
                                            const EmMixture* M)
{
    pgl_device_pavmm_mixture* dst =
        snapshot_mixture_at(hdr, buffer, section_offset, leaf_idx);
    pgl_device_pavmm_lobe* lobes = snapshot_mixture_lobes(dst);
    dst->num_components = M->num_components;
    for (uint32_t k = 0; k < M->num_components; ++k) {
        lobes[k].weight = M->lobes[k].weight;
        lobes[k].kappa = M->lobes[k].kappa;
        lobes[k].mean_direction[0] = M->lobes[k].mean_direction[0];
        lobes[k].mean_direction[1] = M->lobes[k].mean_direction[1];
        lobes[k].mean_direction[2] = M->lobes[k].mean_direction[2];
        lobes[k].normalization = M->lobes[k].normalization;
        lobes[k].e_minus_2_kappa = M->lobes[k].e_minus_2_kappa;
        lobes[k].mean_cosine = M->lobes[k].mean_cosine;
        /* distance + reserved preserved. */
    }
    for (uint32_t k = M->num_components; k < hdr->max_components; ++k) {
        lobes[k].weight = 0.f;
        lobes[k].kappa = 0.f;
        lobes[k].mean_direction[0] = 0.f;
        lobes[k].mean_direction[1] = 0.f;
        lobes[k].mean_direction[2] = 1.f;
        lobes[k].normalization = PGL_DEVICE_ONE_OVER_FOUR_PI;
        lobes[k].e_minus_2_kappa = 1.f;
        lobes[k].mean_cosine = 0.f;
    }
}

/* ---------------------------------------------------------------------- */
/* Spatial-stats pointer math + load / store                              */
/* ---------------------------------------------------------------------- */

OPENPGL_DEVICE_INLINE pgl_device_spatial_stats* snapshot_spatial_stats_at(
    uint8_t* buffer,
    uint32_t section_offset,
    uint32_t leaf_idx)
{
    return reinterpret_cast<pgl_device_spatial_stats*>(
        buffer + section_offset + leaf_idx * (uint32_t)sizeof(pgl_device_spatial_stats));
}

OPENPGL_DEVICE_INLINE const pgl_device_spatial_stats* snapshot_spatial_stats_at(
    const uint8_t* buffer,
    uint32_t section_offset,
    uint32_t leaf_idx)
{
    return reinterpret_cast<const pgl_device_spatial_stats*>(
        buffer + section_offset + leaf_idx * (uint32_t)sizeof(pgl_device_spatial_stats));
}

/* ---------------------------------------------------------------------- */
/* Per-leaf sufficient-stats load / store                                 */
/* ---------------------------------------------------------------------- */

/**
 * Copy a leaf's v1.1 sufficient-statistics record from a device snapshot
 * into an `EmStats`. `section_offset` must come from the header's
 * `offset_surface_suff_stats` or `offset_volume_suff_stats`. The caller
 * is responsible for verifying that the offset is non-zero (i.e. the
 * snapshot actually carries the v1.1 sections); a v1 snapshot has no
 * suff-stats data and the caller should fall back to
 * `em_stats_clear_all` instead.
 *
 * Reads `num_components` lobe-stats records and zero-initialises the
 * EmStats slots past that.
 */
OPENPGL_DEVICE_INLINE void em_load_stats(const pgl_device_field_header* hdr,
                                         const uint8_t* buffer,
                                         uint32_t section_offset,
                                         uint32_t leaf_idx,
                                         EmStats* S)
{
    const pgl_device_pavmm_suff_stats* src =
        snapshot_suff_stats_at(hdr, buffer, section_offset, leaf_idx);
    const pgl_device_pavmm_lobe_stats* lobes = snapshot_lobe_stats(src);
    S->num_components = src->num_components;
    S->normalized = src->normalized;
    S->num_samples = src->num_samples;
    S->overall_num_samples = src->overall_num_samples;
    S->sum_weights = src->sum_weights;
    for (uint32_t k = 0; k < S->num_components; ++k) {
        S->lobes[k].sum_dir[0] = lobes[k].sum_dir[0];
        S->lobes[k].sum_dir[1] = lobes[k].sum_dir[1];
        S->lobes[k].sum_dir[2] = lobes[k].sum_dir[2];
        S->lobes[k].sum_weight = lobes[k].sum_weight;
    }
    for (uint32_t k = S->num_components;
         k < (uint32_t)PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS; ++k) {
        S->lobes[k].sum_dir[0] = 0.f;
        S->lobes[k].sum_dir[1] = 0.f;
        S->lobes[k].sum_dir[2] = 0.f;
        S->lobes[k].sum_weight = 0.f;
    }
}

/**
 * Write a leaf's updated sufficient-statistics record into a snapshot's
 * v1.1 section. Zero-fills slots past `num_components` so a stale
 * snapshot's old per-lobe accumulators don't leak forward.
 */
OPENPGL_DEVICE_INLINE void em_store_stats(const pgl_device_field_header* hdr,
                                          uint8_t* buffer,
                                          uint32_t section_offset,
                                          uint32_t leaf_idx,
                                          const EmStats* S)
{
    pgl_device_pavmm_suff_stats* dst =
        snapshot_suff_stats_at(hdr, buffer, section_offset, leaf_idx);
    pgl_device_pavmm_lobe_stats* lobes = snapshot_lobe_stats(dst);
    dst->num_components = S->num_components;
    dst->normalized = S->normalized;
    dst->num_samples = S->num_samples;
    dst->overall_num_samples = S->overall_num_samples;
    dst->sum_weights = S->sum_weights;
    dst->pad[0] = dst->pad[1] = dst->pad[2] = 0u;
    for (uint32_t k = 0; k < S->num_components; ++k) {
        lobes[k].sum_dir[0] = S->lobes[k].sum_dir[0];
        lobes[k].sum_dir[1] = S->lobes[k].sum_dir[1];
        lobes[k].sum_dir[2] = S->lobes[k].sum_dir[2];
        lobes[k].sum_weight = S->lobes[k].sum_weight;
    }
    for (uint32_t k = S->num_components; k < hdr->max_components; ++k) {
        lobes[k].sum_dir[0] = 0.f;
        lobes[k].sum_dir[1] = 0.f;
        lobes[k].sum_dir[2] = 0.f;
        lobes[k].sum_weight = 0.f;
    }
}

}  // namespace train
}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_TRAIN_SNAPSHOT_H */
