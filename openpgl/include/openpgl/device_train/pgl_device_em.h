// Copyright 2026 (additions for the device-trainer proposal).
// SPDX-License-Identifier: Apache-2.0
//
// Device-callable weighted-EM update for a single PAVMM mixture (one leaf).
//
// Ports openpgl::ParallaxAwareVonMisesFisherWeightedEMFactory's
// `updateMixture` to a header-only, scalar, NVRTC-friendly C++14 form.
// The CPU implementation iterates lobes as `embree::vfloat<VecSize>`
// blocks; here we iterate as plain scalars. Within one CTA we expect
// the caller to either (a) run this serially on a single thread, or
// (b) split the per-sample E-step reduction across the CTA's threads
// and only the M-step pieces of this header are used directly. For the
// M9.0 standalone parity test we use mode (a); the CTA-cooperative
// kernel comes in a follow-up header (see docs/05-gpu-training.md M9.1).
//
// What this header faithfully ports:
//   - WeightedEMFactory::weightedExpectationStep
//   - WeightedEMFactory::handleUnassignedSampleStats
//   - WeightedEMFactory::weightedMaximumAPosteriorStep
//     (estimateMAPWeights + estimateMAPMeanDirectionAndConcentration)
//   - WeightedEMFactory::updateMixture (the convergence loop)
//   - PavmmMixture::_calculateNormalization (per-lobe norm from kappa)
//   - SufficientStatistics::clear / normalize / += / clearAll
//   - MeanCosineToKappa / KappaToMeanCosine
//
// What it deliberately does NOT port:
//   - Adaptive Split-and-Merge (chi-square splitter, merger,
//     partialUpdateMixture). Deferred to M9.4.
//   - Component distance updates (parallax). Deferred to a sibling
//     header; the EM math itself doesn't depend on it.
//   - reprojectSample / prepareSamples. The caller is expected to
//     pass already-reprojected samples (or use plain VMM with
//     parallax disabled, which is the M9.0 test mode).
//
// Numerical fidelity vs CPU:
//   - We use libm `expf` / `logf` / `tanhf` where the CPU uses
//     `embree::fastapprox::exp` and embree's tanh. The same source of
//     drift as the M2 device sampler (PDF parity max rel ~5e-6 there).
//   - The reduction order matches the CPU per-sample loop (lobes
//     vary in inner loop, samples in outer). No SIMT non-associativity
//     in the serial branch.

#ifndef OPENPGL_DEVICE_TRAIN_EM_H
#define OPENPGL_DEVICE_TRAIN_EM_H

#include "../device_format/pgl_device_format.h"
#include "../device_query/pgl_device_attrs.h"
#include "../device_query/pgl_device_query_math.h"

#include <math.h>
#include <stdint.h>

namespace openpgl {
namespace device {
namespace train {

/* ---------------------------------------------------------------------- */
/* Limits                                                                 */
/* ---------------------------------------------------------------------- */

/** Same hard ceiling as the CPU code's `OPENPGL_MAX_KAPPA`. */
#define PGL_DEVICE_EM_MAX_KAPPA 32000.0f

/** Convergence + iteration defaults, mirroring
 *  `WeightedEMFactory::Configuration` so a caller can pass {} and get
 *  the same behavior as the CPU's `ParallaxAwareVonMisesFisherWeightedEMFactory::Configuration{}`. */
#define PGL_DEVICE_EM_DEFAULT_MAX_ITERATIONS 100u
#define PGL_DEVICE_EM_DEFAULT_CONVERGENCE_THRESHOLD 0.0025f
#define PGL_DEVICE_EM_DEFAULT_WEIGHT_PRIOR 0.1f
#define PGL_DEVICE_EM_DEFAULT_MEAN_COSINE_PRIOR 0.0f
#define PGL_DEVICE_EM_DEFAULT_MEAN_COSINE_PRIOR_STRENGTH 0.1f

/* ---------------------------------------------------------------------- */
/* Data types                                                             */
/* ---------------------------------------------------------------------- */

/**
 * One PAVMM lobe in scalar form. Bit-compatible (modulo trailing
 * `distance` + `reserved`) with `pgl_device_pavmm_lobe` in the wire
 * format; we drop the parallax fields here because the EM step itself
 * doesn't touch them — they're maintained by a sibling
 * `update_component_distances` pass.
 */
struct EmLobe
{
    float weight;
    float kappa;
    float mean_direction[3];
    float normalization;
    float e_minus_2_kappa;
    float mean_cosine;
};

/**
 * One PAVMM mixture: up to MAX lobes plus the live count.
 */
struct EmMixture
{
    EmLobe lobes[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];
    uint32_t num_components;
};

/**
 * Per-lobe E-step accumulators (M-step input). Mirrors the per-lobe
 * scalar projection of `SufficientStatistics::sumOfWeightedDirections`
 * and `SufficientStatistics::sumOfWeightedStats`.
 */
struct EmLobeStats
{
    float sum_dir[3];
    float sum_weight;
};

/**
 * Per-leaf sufficient statistics. The M-step's MAP prior interpolates
 * between `currentStats` (this iteration) and `previousStats` (the
 * accumulated history across all prior iterations).
 *
 *   - `num_samples`: the sample count fed into the current E-step.
 *     For `previousStats` this is the *previous* iteration's sample
 *     count, set when `previousStats += currentStats` after each
 *     update.
 *   - `overall_num_samples`: running grand total since the leaf's
 *     mixture was first fit. The M-step uses this as `partialNumSamples =
 *     vmm._weights[k] * overall_num_samples` for the mean-cosine prior.
 *   - `sum_weights`: sum of `sample.weight` over the E-step's samples;
 *     used by `normalize` to rescale per-lobe accumulators.
 *   - `normalized`: 1 after `normalize()` has rescaled accumulators
 *     so that `sum_over_k(lobes[k].sum_weight) == num_samples`.
 *     0 immediately after `clear()` or after the E-step before
 *     normalize().
 */
struct EmStats
{
    EmLobeStats lobes[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];
    float sum_weights;
    float num_samples;
    float overall_num_samples;
    uint32_t num_components;
    uint32_t normalized;
};

/**
 * Per-leaf accumulator for samples whose softAssignment returned false
 * (i.e. the mixture's PDF at that direction collapsed below 1e-16).
 * Per CPU `handleUnassignedSampleStats`, when this accumulator is
 * non-zero after an E-step AND `num_components < MaxComponents`, a
 * new lobe is appended whose initial sufficient stats are the
 * unassigned weights/directions.
 */
struct EmUnassigned
{
    float sum_weight;
    float sum_dir[3];
};

/**
 * One sample fed to the E-step. Layout-compatible with the relevant
 * fields of `openpgl::SampleData` (the CPU code reads only `direction`
 * + `weight` here; everything else is for distance / split-stats / etc.
 * which are handled by sibling passes).
 */
struct EmSample
{
    float direction[3];
    float weight;
};

/**
 * EM configuration. Same defaults as `WeightedEMFactory::Configuration`
 * for the standalone (no split/merge) update path.
 */
struct EmConfig
{
    uint32_t max_em_iterations;
    float convergence_threshold;
    float weight_prior;
    float mean_cosine_prior;
    float mean_cosine_prior_strength;
    float max_mean_cosine;
    float max_kappa;
};

/* ---------------------------------------------------------------------- */
/* MeanCosine <-> Kappa                                                   */
/* ---------------------------------------------------------------------- */

OPENPGL_DEVICE_INLINE float em_kappa_to_mean_cosine(float kappa)
{
    /* CPU: `1/tanh(k) - 1/k` for k>0; else 0. */
    if (kappa > 0.f) {
        const float t = tanhf(kappa);
        if (t > 0.f) {
            return 1.f / t - 1.f / kappa;
        }
    }
    return 0.f;
}

OPENPGL_DEVICE_INLINE float em_mean_cosine_to_kappa(float mean_cosine)
{
    /* CPU: `(r * 3 - r^3) / (1 - r^2)`. Algebraically `r*(3-r^2)/(1-r^2)`.
     * Diverges as r -> 1; caller clamps via `max_mean_cosine`. */
    const float r2 = mean_cosine * mean_cosine;
    return (mean_cosine * 3.f - mean_cosine * r2) / (1.f - r2);
}

OPENPGL_DEVICE_INLINE EmConfig em_default_config()
{
    EmConfig cfg;
    cfg.max_em_iterations = PGL_DEVICE_EM_DEFAULT_MAX_ITERATIONS;
    cfg.convergence_threshold = PGL_DEVICE_EM_DEFAULT_CONVERGENCE_THRESHOLD;
    cfg.weight_prior = PGL_DEVICE_EM_DEFAULT_WEIGHT_PRIOR;
    cfg.mean_cosine_prior = PGL_DEVICE_EM_DEFAULT_MEAN_COSINE_PRIOR;
    cfg.mean_cosine_prior_strength = PGL_DEVICE_EM_DEFAULT_MEAN_COSINE_PRIOR_STRENGTH;
    cfg.max_kappa = PGL_DEVICE_EM_MAX_KAPPA;
    cfg.max_mean_cosine = em_kappa_to_mean_cosine(PGL_DEVICE_EM_MAX_KAPPA);
    return cfg;
}

/* ---------------------------------------------------------------------- */
/* Mixture helpers                                                        */
/* ---------------------------------------------------------------------- */

/**
 * Recompute per-lobe `normalization` and `e_minus_2_kappa` from the
 * lobes' current `kappa`. Mirrors
 * `PavmmMixture::_calculateNormalization`:
 *
 *   eMinus2Kappa = exp(-2 * kappa)
 *   norm         = kappa / (2*pi * (1 - eMinus2Kappa))   if kappa > 0
 *                  1 / (4*pi)                            otherwise
 */
OPENPGL_DEVICE_INLINE void em_recompute_normalizations(EmMixture* M)
{
    for (uint32_t k = 0; k < M->num_components; ++k) {
        const float kappa = M->lobes[k].kappa;
        const float e = expf(-2.f * kappa);
        M->lobes[k].e_minus_2_kappa = e;
        if (kappa > 0.f) {
            M->lobes[k].normalization = kappa / (PGL_DEVICE_TWO_PI * (1.f - e));
        }
        else {
            M->lobes[k].normalization = PGL_DEVICE_ONE_OVER_FOUR_PI;
        }
    }
}

/**
 * Recompute per-lobe `mean_cosine` from the lobes' current `kappa`.
 * Mirrors `PavmmMixture::_calculateMeanCosines`.
 */
OPENPGL_DEVICE_INLINE void em_recompute_mean_cosines(EmMixture* M)
{
    for (uint32_t k = 0; k < M->num_components; ++k) {
        M->lobes[k].mean_cosine = em_kappa_to_mean_cosine(M->lobes[k].kappa);
    }
}

/* ---------------------------------------------------------------------- */
/* SufficientStatistics-style helpers                                     */
/* ---------------------------------------------------------------------- */

/**
 * Clear per-lobe accumulators for `num_components` lobes; reset
 * `sum_weights` / `num_samples` / `normalized` to 0. `overall_num_samples`
 * is preserved (matches CPU `SufficientStatistics::clear`).
 */
OPENPGL_DEVICE_INLINE void em_stats_clear(EmStats* S, uint32_t num_components)
{
    S->num_components = num_components;
    for (uint32_t k = 0; k < num_components; ++k) {
        S->lobes[k].sum_dir[0] = 0.f;
        S->lobes[k].sum_dir[1] = 0.f;
        S->lobes[k].sum_dir[2] = 0.f;
        S->lobes[k].sum_weight = 0.f;
    }
    S->sum_weights = 0.f;
    S->num_samples = 0.f;
    S->normalized = 0u;
}

/**
 * Zero out *all* slots, the way CPU `clearAll` does. Used to bootstrap
 * `currentStats` at the top of an update pass before the first
 * `em_stats_clear` runs inside the E-step.
 */
OPENPGL_DEVICE_INLINE void em_stats_clear_all(EmStats* S)
{
    em_stats_clear(S, PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS);
    S->overall_num_samples = 0.f;
}

OPENPGL_DEVICE_INLINE void em_unassigned_clear(EmUnassigned* U)
{
    U->sum_weight = 0.f;
    U->sum_dir[0] = 0.f;
    U->sum_dir[1] = 0.f;
    U->sum_dir[2] = 0.f;
}

/**
 * `previousStats += currentStats`. Mirrors CPU
 * `SufficientStatistics::operator+=`. Both stats must share
 * `num_components`; the function reads currentStats' first
 * `num_components` lobes.
 *
 *   previous.sum_weights        += current.sum_weights
 *   previous.num_samples        += current.num_samples
 *   previous.overall_num_samples += current.num_samples
 *
 * (Note the asymmetric `overall` accumulation — CPU does this too.)
 */
OPENPGL_DEVICE_INLINE void em_stats_accumulate(EmStats* previous, const EmStats* current)
{
    previous->sum_weights += current->sum_weights;
    previous->num_samples += current->num_samples;
    previous->overall_num_samples += current->num_samples;
    const uint32_t cnt = previous->num_components;
    for (uint32_t k = 0; k < cnt; ++k) {
        previous->lobes[k].sum_dir[0] += current->lobes[k].sum_dir[0];
        previous->lobes[k].sum_dir[1] += current->lobes[k].sum_dir[1];
        previous->lobes[k].sum_dir[2] += current->lobes[k].sum_dir[2];
        previous->lobes[k].sum_weight += current->lobes[k].sum_weight;
    }
}

/**
 * Normalize per-lobe accumulators so that their sum-of-weights equals
 * `num_samples`. Mirrors CPU `SufficientStatistics::normalize(num_samples)`.
 *
 *   sum_weights = sum_over_k(lobes[k].sum_weight)
 *   norm        = num_samples / sum_weights
 *   each lobe's accumulators are scaled by `norm`
 *
 * Caller passes `num_samples` = the count of samples fed to the E-step.
 */
OPENPGL_DEVICE_INLINE void em_stats_normalize(EmStats* S, float num_samples)
{
    S->num_samples = num_samples;
    float sum = 0.f;
    for (uint32_t k = 0; k < S->num_components; ++k) {
        sum += S->lobes[k].sum_weight;
    }
    S->sum_weights = sum;
    if (sum > 0.f) {
        const float norm = num_samples / sum;
        for (uint32_t k = 0; k < S->num_components; ++k) {
            S->lobes[k].sum_dir[0] *= norm;
            S->lobes[k].sum_dir[1] *= norm;
            S->lobes[k].sum_dir[2] *= norm;
            S->lobes[k].sum_weight *= norm;
        }
    }
    S->normalized = 1u;
}

/* ---------------------------------------------------------------------- */
/* E-step                                                                 */
/* ---------------------------------------------------------------------- */

/**
 * Weighted E-step (one CTA's worth of samples for one leaf).
 *
 * Reads:
 *   M->lobes[0..num_components-1] (the current mixture's lobes)
 *   samples[0..num_samples-1]
 *
 * Writes:
 *   *S  — cleared to num_components, then per-lobe accumulators filled.
 *         S->num_samples = num_samples; S->normalized = 0.
 *   *U  — unassigned-sample accumulator (cleared then filled).
 *
 * Returns: the summed weighted log-likelihood
 *   sum_n sample[n].weight * log(softAssign.pdf at sample[n].direction)
 *
 * Algorithm (per CPU `weightedExpectationStep`):
 *   1. For each sample, evaluate vMF PDF at each lobe → softAssign[k].
 *   2. If `sum_k softAssign[k] <= 1e-16`, the sample is "unassigned":
 *      contribute (weight, weight*direction) to *U and skip.
 *   3. Else accumulate `(softAssign[k] / softAssignSum) * sample.weight`
 *      into lobes[k].sum_weight, and same * sample.direction into
 *      lobes[k].sum_dir. Add `sample.weight * log(softAssignSum)` to
 *      the log-likelihood.
 *
 * Note on numerical clamps: CPU computes
 *   eval = norm * embree::fastapprox::exp(kappa * min(cosTheta - 1, 0))
 * The `min(cosTheta-1, 0)` clamps cosTheta to [≤1, ≤1] which prevents
 * `exp` from exploding when floating-point rounding lifts `cosTheta`
 * above 1 (e.g. dotting a unit vector with itself can yield 1+ULP).
 * We replicate the clamp exactly.
 */
OPENPGL_DEVICE_INLINE float em_e_step(const EmMixture* M,
                                      const EmSample* samples,
                                      uint32_t num_samples,
                                      EmStats* S,
                                      EmUnassigned* U)
{
    em_stats_clear(S, M->num_components);
    em_unassigned_clear(U);
    S->num_samples = (float)num_samples;

    float ll = 0.f;
    const uint32_t K = M->num_components;
    /* Lane-local scratch for softAssign[0..K-1] per sample. K ≤ 32. */
    float soft[PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS];

    for (uint32_t n = 0; n < num_samples; ++n) {
        const float dx = samples[n].direction[0];
        const float dy = samples[n].direction[1];
        const float dz = samples[n].direction[2];
        const float w = samples[n].weight;

        float pdf = 0.f;
        for (uint32_t k = 0; k < K; ++k) {
            const float mx = M->lobes[k].mean_direction[0];
            const float my = M->lobes[k].mean_direction[1];
            const float mz = M->lobes[k].mean_direction[2];
            const float cos_theta = dx * mx + dy * my + dz * mz;
            const float cos_theta_m1 = (cos_theta - 1.f) < 0.f ? (cos_theta - 1.f) : 0.f;
            const float eval = M->lobes[k].normalization *
                               expf(M->lobes[k].kappa * cos_theta_m1);
            soft[k] = M->lobes[k].weight * eval;
            pdf += soft[k];
        }

        if (pdf <= 1e-16f) {
            U->sum_weight += w;
            U->sum_dir[0] += dx * w;
            U->sum_dir[1] += dy * w;
            U->sum_dir[2] += dz * w;
            continue;
        }

        ll += w * logf(pdf);

        const float inv_pdf = 1.f / pdf;
        for (uint32_t k = 0; k < K; ++k) {
            const float a = soft[k] * inv_pdf;
            const float aw = a * w;
            S->lobes[k].sum_dir[0] += dx * aw;
            S->lobes[k].sum_dir[1] += dy * aw;
            S->lobes[k].sum_dir[2] += dz * aw;
            S->lobes[k].sum_weight += aw;
        }
    }

    return ll;
}

/**
 * Promote the unassigned-samples bucket into a brand-new lobe (slot
 * `M->num_components`, then increment). Mirrors CPU
 * `handleUnassignedSampleStats`:
 *
 *   currentStats.lobes[new] = (U.sum_dir, U.sum_weight)
 *   previousStats.lobes[new] = zeros
 *   currentStats.num_components += 1
 *   previousStats.num_components += 1
 *   vmm.num_components += 1
 *
 * Caller is responsible for checking
 * `M->num_components < PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS` before
 * calling (matches the CPU `if` gate around the call site).
 *
 * Note: the new lobe's mixture parameters (weight/kappa/mean/norm)
 * stay at whatever was previously in that slot — the M-step's first
 * pass overwrites all of them from the freshly-promoted sufficient
 * stats.
 */
OPENPGL_DEVICE_INLINE void em_handle_unassigned(EmMixture* M,
                                                const EmUnassigned* U,
                                                EmStats* current_stats,
                                                EmStats* previous_stats)
{
    const uint32_t slot = current_stats->num_components;
    current_stats->lobes[slot].sum_weight = U->sum_weight;
    current_stats->lobes[slot].sum_dir[0] = U->sum_dir[0];
    current_stats->lobes[slot].sum_dir[1] = U->sum_dir[1];
    current_stats->lobes[slot].sum_dir[2] = U->sum_dir[2];
    current_stats->num_components += 1u;

    previous_stats->lobes[slot].sum_weight = 0.f;
    previous_stats->lobes[slot].sum_dir[0] = 0.f;
    previous_stats->lobes[slot].sum_dir[1] = 0.f;
    previous_stats->lobes[slot].sum_dir[2] = 0.f;
    previous_stats->num_components += 1u;

    M->num_components += 1u;
}

/* ---------------------------------------------------------------------- */
/* M-step                                                                 */
/* ---------------------------------------------------------------------- */

/**
 * Closed-form MAP weight update. Mirrors CPU `estimateMAPWeights`:
 *
 *   weight[k] = (weight_prior + curr.sumWeight[k] + prev.sumWeight[k])
 *               / (weight_prior * K + curr.numSamples + prev.numSamples)
 */
OPENPGL_DEVICE_INLINE void em_m_step_weights(EmMixture* M,
                                             const EmStats* current_stats,
                                             const EmStats* previous_stats,
                                             const EmConfig* cfg)
{
    const uint32_t K = M->num_components;
    const float ns = current_stats->num_samples + previous_stats->num_samples;
    const float denom = cfg->weight_prior * (float)K + ns;
    const float inv_denom = denom > 0.f ? (1.f / denom) : 0.f;
    for (uint32_t k = 0; k < K; ++k) {
        const float num = cfg->weight_prior +
                          current_stats->lobes[k].sum_weight +
                          previous_stats->lobes[k].sum_weight;
        M->lobes[k].weight = num * inv_denom;
    }
}

/**
 * Closed-form MAP mean-direction + concentration update. Mirrors CPU
 * `estimateMAPMeanDirectionAndConcentration`. Per lobe:
 *
 *   currMean = current.sum_dir / current.sum_weight   (or zero if denom == 0)
 *   prevMean = previous.sum_dir / previous.sum_weight (or zero if denom == 0)
 *   mean_dir = currWeight * currMean + (1-currWeight) * prevMean
 *     where currWeight = current.numSamples / (current.numSamples + previous.numSamples)
 *
 *   meanCosine = |mean_dir|
 *   M->lobes[k].mean_direction = mean_dir / meanCosine (unchanged if meanCosine == 0)
 *   meanCosine = (priorMC * priorStrength + meanCosine * partialNumSamples)
 *                / (priorStrength + partialNumSamples)
 *     where partialNumSamples = M->lobes[k].weight * overallNumSamples
 *   meanCosine = min(meanCosine, max_mean_cosine)
 *   M->lobes[k].kappa = MeanCosineToKappa(meanCosine)
 *
 * Then `_calculateNormalization` runs once at the end (caller's
 * `em_m_step` does this).
 */
OPENPGL_DEVICE_INLINE void em_m_step_mean_kappa(EmMixture* M,
                                                const EmStats* current_stats,
                                                const EmStats* previous_stats,
                                                const EmConfig* cfg)
{
    const uint32_t K = M->num_components;
    const float curr_n = current_stats->num_samples;
    const float prev_n = previous_stats->num_samples;
    const float total_n = curr_n + prev_n;
    /* CPU: `overallNumSamples = currentStats.numSamples +
     *      previousStats.overallNumSamples`. The current iteration's
     *  samples are about to roll into previousStats.overallNumSamples
     *  via the post-loop `previous += current`; right now we count them
     *  here.  */
    const float overall_n = curr_n + previous_stats->overall_num_samples;
    const float curr_weight = total_n > 0.f ? (curr_n / total_n) : 0.f;
    const float prev_weight = 1.f - curr_weight;

    for (uint32_t k = 0; k < K; ++k) {
        const float curr_sw = current_stats->lobes[k].sum_weight;
        float curr_mx = 0.f, curr_my = 0.f, curr_mz = 0.f;
        if (curr_sw > 0.f) {
            const float inv = 1.f / curr_sw;
            curr_mx = current_stats->lobes[k].sum_dir[0] * inv;
            curr_my = current_stats->lobes[k].sum_dir[1] * inv;
            curr_mz = current_stats->lobes[k].sum_dir[2] * inv;
        }
        const float prev_sw = previous_stats->lobes[k].sum_weight;
        float prev_mx = 0.f, prev_my = 0.f, prev_mz = 0.f;
        if (prev_sw > 0.f) {
            const float inv = 1.f / prev_sw;
            prev_mx = previous_stats->lobes[k].sum_dir[0] * inv;
            prev_my = previous_stats->lobes[k].sum_dir[1] * inv;
            prev_mz = previous_stats->lobes[k].sum_dir[2] * inv;
        }
        const float mx = curr_mx * curr_weight + prev_mx * prev_weight;
        const float my = curr_my * curr_weight + prev_my * prev_weight;
        const float mz = curr_mz * curr_weight + prev_mz * prev_weight;
        float mean_cosine = sqrtf(mx * mx + my * my + mz * mz);

        if (mean_cosine > 0.f) {
            const float inv = 1.f / mean_cosine;
            M->lobes[k].mean_direction[0] = mx * inv;
            M->lobes[k].mean_direction[1] = my * inv;
            M->lobes[k].mean_direction[2] = mz * inv;
        }
        /* else: keep existing mean_direction. */

        const float partial_n = M->lobes[k].weight * overall_n;
        const float mc_num = cfg->mean_cosine_prior * cfg->mean_cosine_prior_strength +
                             mean_cosine * partial_n;
        const float mc_denom = cfg->mean_cosine_prior_strength + partial_n;
        if (mc_denom > 0.f) {
            mean_cosine = mc_num / mc_denom;
        }
        if (mean_cosine > cfg->max_mean_cosine) {
            mean_cosine = cfg->max_mean_cosine;
        }
        M->lobes[k].mean_cosine = mean_cosine;
        M->lobes[k].kappa = em_mean_cosine_to_kappa(mean_cosine);
    }
}

/**
 * Run both M-step pieces + the post-step `_calculateNormalization`,
 * matching CPU `weightedMaximumAPosteriorStep`.
 */
OPENPGL_DEVICE_INLINE void em_m_step(EmMixture* M,
                                     const EmStats* current_stats,
                                     const EmStats* previous_stats,
                                     const EmConfig* cfg)
{
    em_m_step_weights(M, current_stats, previous_stats, cfg);
    em_m_step_mean_kappa(M, current_stats, previous_stats, cfg);
    em_recompute_normalizations(M);
}

/* ---------------------------------------------------------------------- */
/* Partial (masked) M-step                                                */
/* ---------------------------------------------------------------------- */

/**
 * Bitmask of lobes to update during a partial M-step. Bit k set ⇒ lobe k
 * is updated; bit k clear ⇒ lobe k's parameters stay frozen.
 *
 * Mirrors CPU's `WeightedEMFactory::PartialFittingMask` (which is an
 * `std::array<bool, MaxComponents>` internally). 32 bits cover the
 * device's `PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS == 32` limit.
 */
using PartialMask = uint32_t;

OPENPGL_DEVICE_INLINE void partial_mask_clear(PartialMask* m) { *m = 0u; }
OPENPGL_DEVICE_INLINE void partial_mask_set(PartialMask* m, uint32_t k) { *m |= (1u << k); }
OPENPGL_DEVICE_INLINE bool partial_mask_is_set(PartialMask m, uint32_t k) {
    return (m & (1u << k)) != 0u;
}

/**
 * Masked variant of `em_m_step_weights`. Only writes M->lobes[k].weight
 * for k where mask bit set. Mirrors CPU `estimatePartialMAPWeights`. */
OPENPGL_DEVICE_INLINE void em_partial_m_step_weights(EmMixture* M,
                                                     PartialMask mask,
                                                     const EmStats* current_stats,
                                                     const EmStats* previous_stats,
                                                     const EmConfig* cfg)
{
    const uint32_t K = M->num_components;
    const float ns = current_stats->num_samples + previous_stats->num_samples;
    const float denom = cfg->weight_prior * (float)K + ns;
    const float inv_denom = denom > 0.f ? (1.f / denom) : 0.f;
    for (uint32_t k = 0; k < K; ++k) {
        if (!partial_mask_is_set(mask, k)) continue;
        const float num = cfg->weight_prior +
                          current_stats->lobes[k].sum_weight +
                          previous_stats->lobes[k].sum_weight;
        M->lobes[k].weight = num * inv_denom;
    }
}

/**
 * Masked variant of `em_m_step_mean_kappa`. Only writes
 * mean_direction/mean_cosine/kappa for k where mask bit set. Mirrors
 * CPU `estimatePartialMAPMeanDirectionAndConcentration`.
 */
OPENPGL_DEVICE_INLINE void em_partial_m_step_mean_kappa(EmMixture* M,
                                                        PartialMask mask,
                                                        const EmStats* current_stats,
                                                        const EmStats* previous_stats,
                                                        const EmConfig* cfg)
{
    const uint32_t K = M->num_components;
    const float curr_n = current_stats->num_samples;
    const float total_n = curr_n + previous_stats->num_samples;
    const float overall_n = curr_n + previous_stats->overall_num_samples;
    const float curr_weight = total_n > 0.f ? (curr_n / total_n) : 0.f;
    const float prev_weight = 1.f - curr_weight;

    for (uint32_t k = 0; k < K; ++k) {
        if (!partial_mask_is_set(mask, k)) continue;

        const float curr_sw = current_stats->lobes[k].sum_weight;
        float curr_mx = 0.f, curr_my = 0.f, curr_mz = 0.f;
        if (curr_sw > 0.f) {
            const float inv = 1.f / curr_sw;
            curr_mx = current_stats->lobes[k].sum_dir[0] * inv;
            curr_my = current_stats->lobes[k].sum_dir[1] * inv;
            curr_mz = current_stats->lobes[k].sum_dir[2] * inv;
        }
        const float prev_sw = previous_stats->lobes[k].sum_weight;
        float prev_mx = 0.f, prev_my = 0.f, prev_mz = 0.f;
        if (prev_sw > 0.f) {
            const float inv = 1.f / prev_sw;
            prev_mx = previous_stats->lobes[k].sum_dir[0] * inv;
            prev_my = previous_stats->lobes[k].sum_dir[1] * inv;
            prev_mz = previous_stats->lobes[k].sum_dir[2] * inv;
        }
        const float mx = curr_mx * curr_weight + prev_mx * prev_weight;
        const float my = curr_my * curr_weight + prev_my * prev_weight;
        const float mz = curr_mz * curr_weight + prev_mz * prev_weight;
        float mean_cosine = sqrtf(mx * mx + my * my + mz * mz);

        if (mean_cosine > 0.f) {
            const float inv = 1.f / mean_cosine;
            M->lobes[k].mean_direction[0] = mx * inv;
            M->lobes[k].mean_direction[1] = my * inv;
            M->lobes[k].mean_direction[2] = mz * inv;
        }

        const float partial_n = M->lobes[k].weight * overall_n;
        const float mc_num = cfg->mean_cosine_prior * cfg->mean_cosine_prior_strength +
                             mean_cosine * partial_n;
        const float mc_denom = cfg->mean_cosine_prior_strength + partial_n;
        if (mc_denom > 0.f) {
            mean_cosine = mc_num / mc_denom;
        }
        if (mean_cosine > cfg->max_mean_cosine) {
            mean_cosine = cfg->max_mean_cosine;
        }
        M->lobes[k].mean_cosine = mean_cosine;
        M->lobes[k].kappa = em_mean_cosine_to_kappa(mean_cosine);
    }
}

OPENPGL_DEVICE_INLINE void em_partial_m_step(EmMixture* M,
                                             PartialMask mask,
                                             const EmStats* current_stats,
                                             const EmStats* previous_stats,
                                             const EmConfig* cfg)
{
    em_partial_m_step_weights(M, mask, current_stats, previous_stats, cfg);
    em_partial_m_step_mean_kappa(M, mask, current_stats, previous_stats, cfg);
    em_recompute_normalizations(M);
}

/* ---------------------------------------------------------------------- */
/* Top-level update loop                                                  */
/* ---------------------------------------------------------------------- */

/**
 * Run the full EM convergence loop for one leaf. Mirrors CPU
 * `WeightedEMFactory::updateMixture`:
 *
 *   currentStats = clearAll;
 *   loop until converged or `max_em_iterations`:
 *     ll = E-step(M, samples, &currentStats, &unassigned)
 *     if unassigned > 0 && M->num_components < MAX:
 *       handle_unassigned(...)
 *     normalize(&currentStats, currentStats.num_samples)
 *     M-step(M, &currentStats, previousStats, cfg)
 *     if iter >= 1: check |ll - prev_ll| / |prev_ll| < threshold
 *   previousStats += currentStats
 *
 * `previous_stats` is mutated in place: on entry it's the running
 * accumulator from prior calls; on exit it includes this call's
 * `currentStats`.
 *
 * Returns the number of EM iterations actually executed (1..max).
 * `out_log_likelihood`, if non-null, is set to the final iteration's
 * log-likelihood (matches CPU `FittingStatistics::summedWeightedLogLikelihood`).
 */
OPENPGL_DEVICE_INLINE uint32_t em_update_mixture(EmMixture* M,
                                                 EmStats* previous_stats,
                                                 const EmSample* samples,
                                                 uint32_t num_samples,
                                                 const EmConfig* cfg,
                                                 float* out_log_likelihood)
{
    EmStats current_stats;
    em_stats_clear_all(&current_stats);

    EmUnassigned unassigned;
    em_unassigned_clear(&unassigned);

    uint32_t iter = 0u;
    bool converged = false;
    float prev_ll = 0.f;
    float inv_prev_ll = 1.f;

    while (!converged && iter < cfg->max_em_iterations) {
        const float ll = em_e_step(M, samples, num_samples, &current_stats, &unassigned);

        if (unassigned.sum_weight > 0.f &&
            current_stats.num_components < (uint32_t)PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS) {
            em_handle_unassigned(M, &unassigned, &current_stats, previous_stats);
        }

        em_stats_normalize(&current_stats, current_stats.num_samples);
        em_m_step(M, &current_stats, previous_stats, cfg);
        ++iter;

        if (iter > 1u) {
            const float diff = ll - prev_ll;
            const float abs_diff = diff < 0.f ? -diff : diff;
            const float rel = abs_diff * inv_prev_ll;
            if (rel < cfg->convergence_threshold) {
                converged = true;
            }
        }
        prev_ll = ll;
        const float abs_ll = ll < 0.f ? -ll : ll;
        inv_prev_ll = abs_ll > 0.f ? (1.f / abs_ll) : 1.f;
    }

    em_stats_accumulate(previous_stats, &current_stats);

    if (out_log_likelihood) {
        *out_log_likelihood = prev_ll;
    }
    return iter;
}

/**
 * Partial EM convergence loop. Mirrors CPU
 * `WeightedEMFactory::partialUpdateMixture`:
 *
 *   currentStats = clearAll;
 *   loop until converged or `max_em_iterations`:
 *     ll = E-step(M, samples, &currentStats, &unassigned)
 *     if unassigned > 0:
 *       handle_unassigned(...)   // may add a new component;
 *                                // CPU also marks it in the mask
 *     normalize(&currentStats)
 *     PARTIAL M-step(M, mask, &currentStats, previousStats, cfg)
 *
 *   previousStats += currentStats
 *
 * The E-step is FULL — samples can be assigned to any lobe. The M-step
 * is masked: only lobes in `mask` get their parameters updated. Frozen
 * lobes keep their pre-split state, preserving the responsibility
 * structure that motivated the split.
 *
 * `mask` is passed by pointer so handle_unassigned can grow it when a
 * new component is created for uncovered samples.
 */
OPENPGL_DEVICE_INLINE uint32_t em_partial_update_mixture(EmMixture* M,
                                                         PartialMask* mask,
                                                         EmStats* previous_stats,
                                                         const EmSample* samples,
                                                         uint32_t num_samples,
                                                         const EmConfig* cfg,
                                                         float* out_log_likelihood)
{
    EmStats current_stats;
    em_stats_clear_all(&current_stats);

    EmUnassigned unassigned;
    em_unassigned_clear(&unassigned);

    uint32_t iter = 0u;
    bool converged = false;
    float prev_ll = 0.f;
    float inv_prev_ll = 1.f;

    while (!converged && iter < cfg->max_em_iterations) {
        const float ll = em_e_step(M, samples, num_samples, &current_stats, &unassigned);

        if (unassigned.sum_weight > 0.f &&
            current_stats.num_components < (uint32_t)PGL_DEVICE_FORMAT_MAX_PAVMM_COMPONENTS) {
            em_handle_unassigned(M, &unassigned, &current_stats, previous_stats);
            /* CPU marks the new component as part of the mask so the
             * partial M-step actually writes it. */
            if (M->num_components > 0u) {
                partial_mask_set(mask, M->num_components - 1u);
            }
        }

        em_stats_normalize(&current_stats, current_stats.num_samples);
        em_partial_m_step(M, *mask, &current_stats, previous_stats, cfg);
        ++iter;

        if (iter > 1u) {
            const float diff = ll - prev_ll;
            const float abs_diff = diff < 0.f ? -diff : diff;
            const float rel = abs_diff * inv_prev_ll;
            if (rel < cfg->convergence_threshold) {
                converged = true;
            }
        }
        prev_ll = ll;
        const float abs_ll = ll < 0.f ? -ll : ll;
        inv_prev_ll = abs_ll > 0.f ? (1.f / abs_ll) : 1.f;
    }

    em_stats_accumulate(previous_stats, &current_stats);

    if (out_log_likelihood) {
        *out_log_likelihood = prev_ll;
    }
    return iter;
}

}  // namespace train
}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_TRAIN_EM_H */
