// Copyright 2026 (additions for the device-trainer proposal).
// SPDX-License-Identifier: Apache-2.0
//
// Per-leaf chi-square mixture-split statistics for the device trainer.
//
// Ports the CPU `VonMisesFisherChiSquareComponentSplitter::ComponentSplitStatistics`
// and its per-sample update step (`UpdateSplitStatistics`) to a
// header-only NVRTC-friendly form. Used by the M9.4 ASMF driver to
// decide which mixture lobes are poorly fitting the empirical
// distribution and need to be split.
//
// The CPU implementation lives in
// openpgl/directional/vmm/VMMChiSquareComponentSplitter.h. It carries
// per-component running accumulators that the splitter consumes when
// deciding to split a lobe; the splitter itself (eigen-decomposition
// of the per-lobe sample covariance + split) is a separate header.
//
// What this header covers:
//   - The `ChiSquareStats` in-memory mirror of `pgl_device_chi_square_stats`.
//   - clear / load / store / decay helpers.
//   - `chi_square_update_sample` — the per-sample update step that
//     accumulates contributions to all active lobes.
//
// What it deliberately doesn't cover (yet — coming in M9.4 next turns):
//   - The actual SplitComponent operation (lobe → 2-lobe split via
//     covariance eigen decomposition).
//   - The getSplitCandidates / threshold-driven split driver loop.
//   - The Merger (lives in its own file on CPU).
//
// Header-only. C++14-compatible. The OPENPGL_ZERO_MEAN code path is
// what the CPU uses by default; we mirror it here. The non-zero-mean
// branch is gated out of the CPU build by `#define OPENPGL_ZERO_MEAN`
// in the CPU header, so this device port mirrors that choice
// statically — no flag plumbing needed.

#ifndef OPENPGL_DEVICE_TRAIN_CHI_SQUARE_H
#define OPENPGL_DEVICE_TRAIN_CHI_SQUARE_H

#include "../device_format/pgl_device_format.h"
#include "../device_query/pgl_device_attrs.h"
#include "../device_query/pgl_device_query_math.h"
#include "pgl_device_em.h"
#include "pgl_device_train_snapshot.h"

#include <math.h>
#include <stdint.h>

namespace openpgl {
namespace device {
namespace train {

/* ---------------------------------------------------------------------- */
/* Data types                                                             */
/* ---------------------------------------------------------------------- */

/**
 * In-memory mirror of `pgl_device_chi_square_lobe_stats`. Same field
 * layout but as a plain C++ struct for in-kernel use.
 */
struct ChiSquareLobeStats
{
    float chi_square_est;
    float split_mean[2];
    float split_covariance[3];  /* (xx, yy, xy) of symmetric 2x2 */
    float num_samples;
    float sum_weights;
    float sum_assigned_samples;
};

/**
 * In-memory mirror of `pgl_device_chi_square_stats` + lobe array.
 */
struct ChiSquareStats
{
    ChiSquareLobeStats lobes[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];
    uint32_t num_components;
};

/* ---------------------------------------------------------------------- */
/* clear / load / store                                                   */
/* ---------------------------------------------------------------------- */

OPENPGL_DEVICE_INLINE void chi_square_stats_clear(ChiSquareStats* s,
                                                  uint32_t num_components)
{
    s->num_components = num_components;
    for (uint32_t k = 0; k < (uint32_t)PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS; ++k) {
        s->lobes[k].chi_square_est = 0.f;
        s->lobes[k].split_mean[0] = 0.f;
        s->lobes[k].split_mean[1] = 0.f;
        s->lobes[k].split_covariance[0] = 0.f;
        s->lobes[k].split_covariance[1] = 0.f;
        s->lobes[k].split_covariance[2] = 0.f;
        s->lobes[k].num_samples = 0.f;
        s->lobes[k].sum_weights = 0.f;
        s->lobes[k].sum_assigned_samples = 0.f;
    }
}

OPENPGL_DEVICE_INLINE uint32_t snapshot_chi_square_stats_stride(const pgl_device_field_header* hdr)
{
    return (uint32_t)sizeof(pgl_device_chi_square_stats) +
           hdr->max_components * (uint32_t)sizeof(pgl_device_chi_square_lobe_stats);
}

OPENPGL_DEVICE_INLINE pgl_device_chi_square_stats* snapshot_chi_square_stats_at(
    const pgl_device_field_header* hdr,
    uint8_t* buffer,
    uint32_t section_offset,
    uint32_t leaf_idx)
{
    return reinterpret_cast<pgl_device_chi_square_stats*>(
        buffer + section_offset + leaf_idx * snapshot_chi_square_stats_stride(hdr));
}

OPENPGL_DEVICE_INLINE const pgl_device_chi_square_stats* snapshot_chi_square_stats_at(
    const pgl_device_field_header* hdr,
    const uint8_t* buffer,
    uint32_t section_offset,
    uint32_t leaf_idx)
{
    return reinterpret_cast<const pgl_device_chi_square_stats*>(
        buffer + section_offset + leaf_idx * snapshot_chi_square_stats_stride(hdr));
}

OPENPGL_DEVICE_INLINE pgl_device_chi_square_lobe_stats* snapshot_chi_square_lobe_stats(
    pgl_device_chi_square_stats* s)
{
    return reinterpret_cast<pgl_device_chi_square_lobe_stats*>(s + 1);
}

OPENPGL_DEVICE_INLINE const pgl_device_chi_square_lobe_stats* snapshot_chi_square_lobe_stats(
    const pgl_device_chi_square_stats* s)
{
    return reinterpret_cast<const pgl_device_chi_square_lobe_stats*>(s + 1);
}

OPENPGL_DEVICE_INLINE void chi_square_stats_load(const pgl_device_field_header* hdr,
                                                 const uint8_t* buffer,
                                                 uint32_t section_offset,
                                                 uint32_t leaf_idx,
                                                 ChiSquareStats* s)
{
    const pgl_device_chi_square_stats* src =
        snapshot_chi_square_stats_at(hdr, buffer, section_offset, leaf_idx);
    const pgl_device_chi_square_lobe_stats* lobes = snapshot_chi_square_lobe_stats(src);
    s->num_components = src->num_components;
    for (uint32_t k = 0; k < (uint32_t)PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS; ++k) {
        s->lobes[k].chi_square_est       = lobes[k].chi_square_est;
        s->lobes[k].split_mean[0]        = lobes[k].split_mean[0];
        s->lobes[k].split_mean[1]        = lobes[k].split_mean[1];
        s->lobes[k].split_covariance[0]  = lobes[k].split_covariance[0];
        s->lobes[k].split_covariance[1]  = lobes[k].split_covariance[1];
        s->lobes[k].split_covariance[2]  = lobes[k].split_covariance[2];
        s->lobes[k].num_samples          = lobes[k].num_samples;
        s->lobes[k].sum_weights          = lobes[k].sum_weights;
        s->lobes[k].sum_assigned_samples = lobes[k].sum_assigned_samples;
    }
}

OPENPGL_DEVICE_INLINE void chi_square_stats_store(const pgl_device_field_header* hdr,
                                                  uint8_t* buffer,
                                                  uint32_t section_offset,
                                                  uint32_t leaf_idx,
                                                  const ChiSquareStats* s)
{
    pgl_device_chi_square_stats* dst =
        snapshot_chi_square_stats_at(hdr, buffer, section_offset, leaf_idx);
    pgl_device_chi_square_lobe_stats* lobes = snapshot_chi_square_lobe_stats(dst);
    dst->num_components = s->num_components;
    dst->pad[0] = dst->pad[1] = dst->pad[2] = 0u;
    for (uint32_t k = 0; k < hdr->max_components; ++k) {
        lobes[k].chi_square_est       = s->lobes[k].chi_square_est;
        lobes[k].split_mean[0]        = s->lobes[k].split_mean[0];
        lobes[k].split_mean[1]        = s->lobes[k].split_mean[1];
        lobes[k].split_covariance[0]  = s->lobes[k].split_covariance[0];
        lobes[k].split_covariance[1]  = s->lobes[k].split_covariance[1];
        lobes[k].split_covariance[2]  = s->lobes[k].split_covariance[2];
        lobes[k].num_samples          = s->lobes[k].num_samples;
        lobes[k].sum_weights          = s->lobes[k].sum_weights;
        lobes[k].sum_assigned_samples = s->lobes[k].sum_assigned_samples;
    }
}

/**
 * Decay every accumulator by `alpha`. Mirrors CPU
 * `ComponentSplitStatistics::decay(alpha)`. Applied after a kd-tree
 * spatial split (alongside `em_stats_decay` on the EM accumulators)
 * so the freshly-split leaves don't carry full pre-split chi-square
 * mass.
 *
 * Note that `chi_square_est` is a running Monte Carlo MEAN, not a sum
 * — so it shouldn't be decayed directly. The CPU code mirrors that:
 * `ComponentSplitStatistics::decay` decays only the sum-style fields
 * (numSamples, sumWeights, sumAssignedSamples, covariance accumulator)
 * and leaves `chi_square_est` alone. We do the same here.
 */
OPENPGL_DEVICE_INLINE void chi_square_stats_decay(ChiSquareStats* s, float alpha)
{
    for (uint32_t k = 0; k < s->num_components; ++k) {
        s->lobes[k].split_mean[0]        *= alpha;
        s->lobes[k].split_mean[1]        *= alpha;
        s->lobes[k].split_covariance[0]  *= alpha;
        s->lobes[k].split_covariance[1]  *= alpha;
        s->lobes[k].split_covariance[2]  *= alpha;
        s->lobes[k].num_samples          *= alpha;
        s->lobes[k].sum_weights          *= alpha;
        s->lobes[k].sum_assigned_samples *= alpha;
        /* chi_square_est is left alone — see comment above. */
    }
}

/* ---------------------------------------------------------------------- */
/* Per-sample chi-square update                                           */
/* ---------------------------------------------------------------------- */

/**
 * Equivalent of CPU `ComponentSplitStatistics::UpdateSplitStatistics`
 * inner loop body, for one sample. Adds this sample's contribution
 * to the per-lobe accumulators.
 *
 *   stats:               in/out per-leaf accumulators
 *   M:                   the leaf's current PAVMM mixture (sampled to
 *                        compute the per-lobe softAssign)
 *   sample_direction:    unit-length sample direction
 *   sample_weight:       `SampleData::weight`
 *   sample_pdf:          `SampleData::pdf` — the PDF the path-tracer
 *                        used when sampling this direction (NOT the
 *                        mixture's PDF). The chi-square estimator
 *                        uses both this and the mixture PDF.
 *   mc_estimate:         the per-leaf Monte Carlo estimate of the
 *                        integral being fit (radiance / importance).
 *                        Computed CPU-side as
 *                        `suff_stats.sum_weights / suff_stats.num_samples`.
 *
 * Returns true if the sample was assigned (softAssign succeeded);
 * false if pdf was below 1e-16 and the sample was discarded. Matches
 * the CPU early-return inside the `if (vmm.softAssignment(...))`
 * check.
 *
 * Math mirror (CPU lines 450-516):
 *   - vmfPDF[k] = softAssign[k] * softAssign.pdf  (component pdf)
 *   - partialValuePDF[k] = vmfPDF[k] * value / (mc_estimate * softAssign.pdf)
 *     where value = weight * sample.pdf
 *   - chi_sq[k] = value² * vmfPDF[k] / (mc_estimate² * softAssign.pdf²)
 *               - 2 * partialValuePDF[k]
 *               + vmfPDF[k]
 *     ÷ sample.pdf
 *     gated to 0 when softAssign[k] == 0
 *   - num_samples[k] += 1
 *   - sum_assigned[k] += softAssign[k]
 *   - chi_square_est[k] += (chi_sq[k] - chi_square_est[k]) / num_samples[k]
 *   - assigned_w = softAssign[k] * weight
 *   - sum_weights[k] += assigned_w
 *   - (OPENPGL_ZERO_MEAN, the CPU default):
 *     covariance[k].xx += assigned_w * lx²
 *     covariance[k].yy += assigned_w * ly²
 *     covariance[k].xy += assigned_w * lx * ly
 *     where (lx, ly) = sample_direction's coordinates in lobe k's
 *           local tangent frame (built around the lobe's mean
 *           direction; the local z-axis is the mean direction).
 *
 * The local-frame projection uses `make_frame` from
 * pgl_device_query_math.h. The inverse of an orthonormal frame
 * matrix is its transpose, so the local-x is dot(frame.dx, sample),
 * local-y is dot(frame.dy, sample) — no matrix inversion needed.
 */
OPENPGL_DEVICE_INLINE bool chi_square_update_sample(ChiSquareStats* stats,
                                                    const EmMixture* M,
                                                    vec3f sample_direction,
                                                    float sample_weight,
                                                    float sample_pdf,
                                                    float mc_estimate)
{
    const uint32_t K = M->num_components;
    /* Lane-local scratch for softAssign[0..K-1]. */
    float soft_unnorm[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];

    /* Mirror of EmMixture::softAssignment — compute the unnormalised
     * per-lobe PDF, the total pdf, then normalise. Same numeric
     * formulation as in em_e_step (libm expf clamp-and-eval). */
    float pdf = 0.f;
    for (uint32_t k = 0; k < K; ++k) {
        const float mx = M->lobes[k].mean_direction[0];
        const float my = M->lobes[k].mean_direction[1];
        const float mz = M->lobes[k].mean_direction[2];
        const float cos_theta = sample_direction.x * mx +
                                sample_direction.y * my +
                                sample_direction.z * mz;
        const float cos_theta_m1 = (cos_theta - 1.f) < 0.f ? (cos_theta - 1.f) : 0.f;
        const float eval = M->lobes[k].normalization *
                           expf(M->lobes[k].kappa * cos_theta_m1);
        soft_unnorm[k] = M->lobes[k].weight * eval;
        pdf += soft_unnorm[k];
    }
    if (pdf <= 1e-16f) {
        return false;
    }

    /* Per-sample constants. */
    const float value = sample_weight * sample_pdf;
    const float inv_mc = mc_estimate > 0.f ? (1.f / mc_estimate) : 0.f;
    const float inv_mc_sq = inv_mc * inv_mc;
    const float inv_sample_pdf = sample_pdf > 0.f ? (1.f / sample_pdf) : 0.f;

    for (uint32_t k = 0; k < K; ++k) {
        /* softAssign in [0,1] is the NORMALISED assignment that
         * CPU's softAssign.assignments[k] returns. CPU's vmfPDF =
         * assignments[k] * softAssign.pdf — substituting back, that's
         * just soft_unnorm[k] (unnormalised), which is what we have
         * directly. */
        const float assign_norm = soft_unnorm[k] / pdf;
        const float vmf_pdf = soft_unnorm[k];

        const float partial_value_pdf = vmf_pdf * value * inv_mc / pdf;

        float chi_sq = value * value * vmf_pdf * inv_mc_sq / (pdf * pdf);
        chi_sq -= 2.f * partial_value_pdf;
        chi_sq += vmf_pdf;
        chi_sq *= inv_sample_pdf;

        if (assign_norm <= 0.f) chi_sq = 0.f;

        /* Update accumulators. */
        ChiSquareLobeStats* L = &stats->lobes[k];
        L->sum_assigned_samples += assign_norm;
        L->num_samples += 1.f;
        L->chi_square_est += (chi_sq - L->chi_square_est) / L->num_samples;

        /* Tangent-frame projection: local-x = dot(frame.dx, sample),
         * local-y = dot(frame.dy, sample). Build frame around lobe
         * mean direction. */
        const vec3f mean_dir = make_vec3f(M->lobes[k].mean_direction[0],
                                          M->lobes[k].mean_direction[1],
                                          M->lobes[k].mean_direction[2]);
        vec3f dx, dy, dz;
        make_frame(mean_dir, &dx, &dy, &dz);
        const float lx = dot(dx, sample_direction);
        const float ly = dot(dy, sample_direction);

        const float assigned_w = assign_norm * sample_weight;
        L->sum_weights += assigned_w;

        /* OPENPGL_ZERO_MEAN: split_mean stays at zero (no-op add of
         * Vec2(0,0)); covariance gets sample-squared accumulator. */
        L->split_covariance[0] += assigned_w * lx * lx;
        L->split_covariance[1] += assigned_w * ly * ly;
        L->split_covariance[2] += assigned_w * lx * ly;
    }

    return true;
}

}  // namespace train
}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_TRAIN_CHI_SQUARE_H */
