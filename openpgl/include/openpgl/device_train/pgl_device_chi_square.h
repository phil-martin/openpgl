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
    /* Defensive clamp: the CPU writer can leave num_components in a state
     * that diverges from the mixture's count when ASMF has been running
     * for many iterations on a real-Cycles Field. Cap to the wire-format
     * max so the downstream merger/split code stays in-bounds even if the
     * loaded value was corrupt. */
    uint32_t nc = src->num_components;
    if (nc > (uint32_t)PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS) {
        nc = (uint32_t)PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS;
    }
    s->num_components = nc;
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

/* ---------------------------------------------------------------------- */
/* SplitComponent                                                         */
/* ---------------------------------------------------------------------- */

/**
 * Result of trying to split one mixture lobe.
 *
 *   ok:                  true if the split fired; false if kappa hit
 *                        the safety cap (OPENPGL_MAX_KAPPA * 0.9) or
 *                        the per-lobe covariance was degenerate AND
 *                        the lobe carries fewer than 2 assigned
 *                        samples. Caller skips the lobe and moves on.
 *   new_lobe_idx:        slot the new (right) lobe was written into
 *                        (always `M->num_components` pre-split, which
 *                        is post-increment to num_components-1).
 *   eigen_value_split:   `D` from the CPU code; used by some callers
 *                        for diagnostics.
 */
struct ChiSquareSplitResult
{
    bool ok;
    uint32_t new_lobe_idx;
    float eigen_value_split;
};

/**
 * Map a 2D tangent-plane coordinate back to a 3D direction on the unit
 * sphere. Mirrors CPU `Map2DTo3D<...>` with `#define OPENPGL_USE_LOGMAP`
 * (the CPU default):
 *
 *   len  = sqrt(x² + y²)
 *   sinc = sin(len) / len
 *   z    = cos(len)
 *   (x', y') = (x, y) * sinc       when len > 0; (0, 0) otherwise
 *
 * Caller should ensure `len < pi` (the CPU code asserts).
 */
OPENPGL_DEVICE_INLINE vec3f log_map_2d_to_3d(float x, float y)
{
    const float len = sqrtf(x * x + y * y);
    if (len > 0.f) {
        const float sinc = sinf(len) / len;
        return make_vec3f(x * sinc, y * sinc, cosf(len));
    }
    return make_vec3f(0.f, 0.f, 1.f);
}

/**
 * Split one mixture lobe `idx` into two using the chi-square covariance
 * eigen-decomposition. Mirrors CPU `SplitComponent` in
 * VMMChiSquareComponentSplitter.h:526. On success:
 *
 *   - `M->lobes[idx]` is overwritten with the new "left" lobe.
 *   - `M->lobes[new_lobe_idx]` is the new "right" lobe.
 *   - Both lobes inherit the original's weight halved.
 *   - Both lobes get a mean direction computed by:
 *       split_mean ± (eigenVector0 * eigenValue0 * 0.5)  in 2D
 *       → unit 3D via log_map_2d_to_3d
 *       → world via frame_to_world around the original mean direction
 *   - Both lobes' mean_cosine = original.meanCosine / |dot(orig_dir, new_dir)|,
 *     clamped to KappaToMeanCosine(max_kappa). kappa rederived via
 *     em_mean_cosine_to_kappa.
 *   - M->num_components += 1.
 *   - Per-lobe normalizations recomputed.
 *
 *   - `S` (the leaf's EM sufficient stats):
 *       sumOfWeightedStats[idx]  /= 2, copied to new slot
 *       sumOfWeightedDirections[idx]/new_slot reassigned from
 *         (new_meanDir × new_meanCosine × halved_sumStats)
 *       num_components += 1
 *
 *   - `stats` (the chi-square accumulators for this leaf):
 *       both idx and new_lobe_idx slots are zeroed; new MC chi-square
 *       estimates start fresh on the next E-step.
 *
 * `S` may be null if the caller doesn't carry suff_stats on this
 * code path (early initial fits where stats are about to be fully
 * cleared). The chi-square `stats` parameter is required.
 */
OPENPGL_DEVICE_INLINE ChiSquareSplitResult chi_square_split_component(
    EmMixture* M,
    EmStats* S,
    ChiSquareStats* stats,
    uint32_t idx,
    float max_mean_cosine,
    float max_kappa)
{
    ChiSquareSplitResult R;
    R.ok = false;
    R.new_lobe_idx = 0u;
    R.eigen_value_split = 0.f;

    if (M->lobes[idx].kappa >= max_kappa * 0.9f) {
        return R;  /* safety cap — splitting an over-concentrated lobe
                    * yields ill-conditioned children. */
    }

    /* Pull the chi-square accumulators for this lobe. */
    const ChiSquareLobeStats& chi = stats->lobes[idx];
    const float num_assigned = chi.sum_assigned_samples;
    const float sum_w = chi.sum_weights;
    const float inv_sum_w = sum_w > 0.f ? (1.f / sum_w) : 0.f;

    /* 2D split mean is stored zero with OPENPGL_ZERO_MEAN. */
    const float split_mean_x = chi.split_mean[0];
    const float split_mean_y = chi.split_mean[1];

    /* Covariance / sum_weights → true 2x2 covariance. */
    const float c_xx = chi.split_covariance[0] * inv_sum_w;
    const float c_yy = chi.split_covariance[1] * inv_sum_w;
    const float c_xy = chi.split_covariance[2] * inv_sum_w;

    /* 2x2 closed-form eigen-decomposition.
     *   D  = sqrt((cxx - cyy)² + 4 * cxy²) / 2
     *   λ₀ = (cxx + cyy) / 2 + D     (larger)
     *   λ₁ = (cxx + cyy) / 2 - D
     *   v₀ = (-cxy, cxx - λ₀)        (in the larger-eigenvalue direction) */
    const float diff = c_xx - c_yy;
    const float D = sqrtf(diff * diff + c_xy * c_xy * 4.f) * 0.5f;
    const float lambda0 = (c_xx + c_yy) * 0.5f + D;
    R.eigen_value_split = D;

    float v0x = -c_xy;
    float v0y = c_xx - lambda0;
    const float v0_len = sqrtf(v0x * v0x + v0y * v0y);
    if (v0_len > 0.f) {
        const float inv = 1.f / v0_len;
        v0x *= inv;
        v0y *= inv;
    }

    /* Pull the lobe's current world-space mean direction; build a
     * tangent-plane frame around it. */
    const vec3f mean_dir = make_vec3f(M->lobes[idx].mean_direction[0],
                                      M->lobes[idx].mean_direction[1],
                                      M->lobes[idx].mean_direction[2]);
    const float mean_cosine = M->lobes[idx].mean_cosine;

    vec3f dx, dy, dz;
    make_frame(mean_dir, &dx, &dy, &dz);

    /* Default to halved weights + same mean direction (the "D too small"
     * fallback). */
    const float old_weight = M->lobes[idx].weight;
    const float new_w0 = old_weight * 0.5f;
    const float new_w1 = new_w0;
    vec3f new_dir0 = mean_dir;
    vec3f new_dir1 = mean_dir;
    float new_mc0 = mean_cosine;
    float new_mc1 = mean_cosine * mean_cosine;

    if (D > 1e-8f) {
        /* Place the two new lobes along the larger eigen-direction,
         * offset by half the corresponding eigenvalue. */
        const float off = lambda0 * 0.5f;
        const float md0x_2d = split_mean_x + v0x * off;
        const float md0y_2d = split_mean_y + v0y * off;
        const float md1x_2d = split_mean_x - v0x * off;
        const float md1y_2d = split_mean_y - v0y * off;

        const vec3f local0 = log_map_2d_to_3d(md0x_2d, md0y_2d);
        const vec3f local1 = log_map_2d_to_3d(md1x_2d, md1y_2d);

        new_dir0 = frame_to_world(dx, dy, dz, local0);
        new_dir1 = frame_to_world(dx, dy, dz, local1);

        const float cos0 = mean_dir.x * new_dir0.x +
                           mean_dir.y * new_dir0.y +
                           mean_dir.z * new_dir0.z;
        const float abs_cos0 = cos0 < 0.f ? -cos0 : cos0;
        if (abs_cos0 > 0.f) {
            new_mc0 = mean_cosine / abs_cos0;
        }
        if (new_mc0 > max_mean_cosine) new_mc0 = max_mean_cosine;
        new_mc1 = new_mc0;
    }
    else if (num_assigned < 2.f) {
        /* Degenerate covariance AND too few samples to safely split. */
        return R;
    }

    /* Allocate the new (right) lobe slot at the end of the mixture. */
    const uint32_t new_idx = M->num_components;
    R.new_lobe_idx = new_idx;

    /* Write the new lobes' state. _calculateNormalization equivalent
     * runs at the end via em_recompute_normalizations. */
    M->lobes[idx].weight = new_w0;
    M->lobes[idx].mean_direction[0] = new_dir0.x;
    M->lobes[idx].mean_direction[1] = new_dir0.y;
    M->lobes[idx].mean_direction[2] = new_dir0.z;
    M->lobes[idx].mean_cosine = new_mc0;
    M->lobes[idx].kappa = em_mean_cosine_to_kappa(new_mc0);

    M->lobes[new_idx].weight = new_w1;
    M->lobes[new_idx].mean_direction[0] = new_dir1.x;
    M->lobes[new_idx].mean_direction[1] = new_dir1.y;
    M->lobes[new_idx].mean_direction[2] = new_dir1.z;
    M->lobes[new_idx].mean_cosine = new_mc1;
    M->lobes[new_idx].kappa = em_mean_cosine_to_kappa(new_mc1);
    /* normalization + e_minus_2_kappa filled in by em_recompute below. */

    M->num_components = new_idx + 1u;
    em_recompute_normalizations(M);

    /* SufficientStatistics::splitComponentsStats — split EM sum
     * accumulators between the two new slots. */
    if (S) {
        const float old_sum_w = S->lobes[idx].sum_weight;
        const float half_sum_w = old_sum_w * 0.5f;
        S->lobes[idx].sum_weight = half_sum_w;
        S->lobes[idx].sum_dir[0] = new_dir0.x * new_mc0 * half_sum_w;
        S->lobes[idx].sum_dir[1] = new_dir0.y * new_mc0 * half_sum_w;
        S->lobes[idx].sum_dir[2] = new_dir0.z * new_mc0 * half_sum_w;
        S->lobes[new_idx].sum_weight = half_sum_w;
        S->lobes[new_idx].sum_dir[0] = new_dir1.x * new_mc1 * half_sum_w;
        S->lobes[new_idx].sum_dir[1] = new_dir1.y * new_mc1 * half_sum_w;
        S->lobes[new_idx].sum_dir[2] = new_dir1.z * new_mc1 * half_sum_w;
        S->num_components = new_idx + 1u;
    }

    /* Zero both lobes' chi-square accumulators — they're fresh
     * components from the next E-step's perspective. */
    ChiSquareLobeStats* L0 = &stats->lobes[idx];
    ChiSquareLobeStats* L1 = &stats->lobes[new_idx];
    L0->chi_square_est = 0.f;
    L0->split_mean[0] = 0.f;
    L0->split_mean[1] = 0.f;
    L0->split_covariance[0] = 0.f;
    L0->split_covariance[1] = 0.f;
    L0->split_covariance[2] = 0.f;
    L0->num_samples = 0.f;
    L0->sum_weights = 0.f;
    L0->sum_assigned_samples = 0.f;
    *L1 = *L0;
    stats->num_components = new_idx + 1u;

    R.ok = true;
    return R;
}

/* ---------------------------------------------------------------------- */
/* Threshold-driven split driver                                          */
/* ---------------------------------------------------------------------- */

/**
 * Mirror of the CPU split loop in
 * `AdaptiveSplitAndMergeFactory::update`:
 *
 *   splitComps = splittingStatistics.getSplitCandidates()  // sorted ↓
 *   for c in splitComps:
 *       if c.chiSquareEst > splittingThreshold AND vmm.numComponents < MaxComp:
 *           splitter.SplitComponent(vmm, splitStats, suffStats, c.componentIndex)
 *
 * Returns the number of splits actually performed.
 *
 * Implementation notes:
 *   - Snapshot the per-lobe chi-square value + index BEFORE we start
 *     mutating the mixture. CPU getSplitCandidates does this via a
 *     std::vector copy; here we copy into a local 32-slot array (K ≤ 32
 *     so the cost is negligible).
 *   - Sort descending. Bubble sort over ≤ 32 elements is fine.
 *   - Walk the sorted list, fire splits until either the chi-square
 *     drops below threshold or num_components hits the cap.
 *   - `chi_square_split_component` zeros the chi-square stats of the
 *     two new slots (target + new_lobe_idx), so a sorted-pre-split
 *     copy of chi_square values stays usable across the loop.
 */
/**
 * `out_mask` (optional, can be nullptr) — if non-null, set to a bitmask
 * of all lobe indices that participated in a split (both the source lobe
 * index and the new lobe index, for each successful split). Used by
 * the iter 39 partialUpdateMixture call after the split sweep so the
 * masked EM re-fit only refines the split lobes.
 */
OPENPGL_DEVICE_INLINE uint32_t chi_square_perform_splits(
    EmMixture* M,
    EmStats* S,
    ChiSquareStats* stats,
    float splitting_threshold,
    float max_mean_cosine,
    float max_kappa,
    PartialMask* out_mask = nullptr)
{
    if (out_mask) partial_mask_clear(out_mask);
    const uint32_t K0 = M->num_components;
    if (K0 == 0u) return 0u;

    uint32_t indices[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];
    float chi_values[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];
    for (uint32_t k = 0; k < K0; ++k) {
        indices[k] = k;
        chi_values[k] = stats->lobes[k].chi_square_est;
    }

    /* Descending bubble sort. Matches CPU std::sort with
     * `a > b` comparator. K ≤ 32 → ≤ 496 comparisons. */
    for (uint32_t i = 0; i + 1u < K0; ++i) {
        for (uint32_t j = i + 1u; j < K0; ++j) {
            if (chi_values[j] > chi_values[i]) {
                const float tv = chi_values[i];
                chi_values[i] = chi_values[j];
                chi_values[j] = tv;
                const uint32_t ti = indices[i];
                indices[i] = indices[j];
                indices[j] = ti;
            }
        }
    }

    uint32_t splits = 0u;
    for (uint32_t i = 0; i < K0; ++i) {
        if (chi_values[i] <= splitting_threshold) break;
        if (M->num_components >= (uint32_t)PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS) break;
        const ChiSquareSplitResult R = chi_square_split_component(
            M, S, stats, indices[i], max_mean_cosine, max_kappa);
        if (R.ok) {
            ++splits;
            if (out_mask) {
                partial_mask_set(out_mask, indices[i]);
                partial_mask_set(out_mask, R.new_lobe_idx);
            }
        }
    }
    return splits;
}

}  // namespace train
}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_TRAIN_CHI_SQUARE_H */
