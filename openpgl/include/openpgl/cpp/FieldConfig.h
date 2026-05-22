// Copyright 2023 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../openpgl.h"

namespace openpgl
{
namespace cpp
{

struct Field;

/**
 * @brief The configuration for used to initialize the guiding Field.
 * 
 * This class contains and defines all parameters needed to initialize a guiding Field object.
 * These parameters contain the spatial structure or directional distribution types and the parameters
 * to set up their building (i.e, sub-division behavior) and training.  
 */
struct FieldConfig
{

    FieldConfig() = default;

    ~FieldConfig() = default;

    FieldConfig(const FieldConfig&) = delete;

    /**
     * @brief Initializes the field configurations by setting all default parameters for a given combination
     * of spatial structure and directional distribution type and some additional parameters.
     * 
     * @param spatialType The spatial structure type.
     * @param directionalType The directional distribution type.
     * @param deterministic If the training/updating of the field should be deterministic (default = true).
     * @param maxSamplesPerLeaf The maximum number of samples per tree node (default = 32K).
     */
    void Init(const PGL_SPATIAL_STRUCTURE_TYPE spatialType, const PGL_DIRECTIONAL_DISTRIBUTION_TYPE directionalType, const bool deterministic = true, const size_t maxSamplesPerLeaf = 32000);

    /**
     * @brief Sets the maximum depth of the tree structure (e.g., 16).
     * 
     * @param maxDepth The maximum depth of the tree structure.
     */
    void SetSpatialStructureArgMaxDepth(const size_t maxDepth);

    /**
     * @brief For debugging and benchmarking the update of the spatial structure this function can disable
     * the training of the directional distribution during the update iterations.
     *
     * @param fitRegions If the directional distributions should be trained during an update iteration.
     */
    void SetDebugArgFitRegions(const bool fitRegions);

    /**
     * @brief Enables / disables stochastic K-nearest-neighbour lookup in
     * the kdtree spatial structure. Default ON.
     *
     * When ON, `SurfaceSamplingDistribution::Init` consumes its
     * `sample1D` argument to probabilistically pick among the K nearest
     * regions to the query position (smoother PDFs across leaf
     * boundaries). When OFF, Init returns the single kdtree-leaf region
     * deterministically (sample1D ignored).
     *
     * This setter exists primarily for device-snapshot parity testing:
     * the GPU snapshot path does not ship the KNN search tree and
     * cannot do KNN lookup, so toggling this off on the live Field is
     * the simplest way to force CPU rendering into the same query
     * regime the GPU is in.
     */
    void SetSpatialStructureArgKnnLookup(const bool knnLookup);

    /**
     * @brief Enables / disables the Adaptive-Split-and-Merge driver for
     * the (PA)VMM directional distribution. Default ON.
     *
     * Useful for device-trainer parity testing: with ASMF off, the
     * per-leaf training is just `WeightedEMFactory::updateMixture`,
     * which the device-side `em_update_mixture` ports verbatim. With
     * ASMF on, the CPU side also runs chi-square split / KL merge of
     * mixture lobes (a separate machine not yet ported to device).
     *
     * Only the VMM and PAVMM directional types react to this flag —
     * other types ignore it.
     */
    void SetUseSplitAndMerge(const bool useSplitAndMerge);

    friend struct openpgl::cpp::Field;
    private:
        PGLFieldArguments m_args;
};

OPENPGL_INLINE void FieldConfig::Init(const PGL_SPATIAL_STRUCTURE_TYPE spatialType, const PGL_DIRECTIONAL_DISTRIBUTION_TYPE directionalType, const bool deterministic, const size_t maxSamplesPerLeaf){
    pglFieldArgumentsSetDefaults(m_args, spatialType, directionalType, deterministic, maxSamplesPerLeaf);
}

OPENPGL_INLINE void FieldConfig::SetDebugArgFitRegions(const bool fitRegions){
    m_args.debugArguments.fitRegions = fitRegions;
}

OPENPGL_INLINE void FieldConfig::SetSpatialStructureArgMaxDepth(const size_t maxDepth){
    reinterpret_cast<PGLKDTreeArguments *>(m_args.spatialSturctureArguments)->maxDepth = maxDepth;
}

OPENPGL_INLINE void FieldConfig::SetSpatialStructureArgKnnLookup(const bool knnLookup){
    reinterpret_cast<PGLKDTreeArguments *>(m_args.spatialSturctureArguments)->knnLookup = knnLookup;
}

OPENPGL_INLINE void FieldConfig::SetUseSplitAndMerge(const bool useSplitAndMerge){
    /* Only meaningful for the (PA)VMM directional types; benign no-op for
     * others since the directionalDistributionArguments pointer is still
     * a PGLVMMFactoryArguments instance even when the spatial config
     * picks a different distribution type — pglFieldArgumentsSetDefaults
     * allocates the PGLVMMFactoryArguments unconditionally. */
    reinterpret_cast<PGLVMMFactoryArguments *>(m_args.directionalDistributionArguments)->useSplitAndMerge = useSplitAndMerge;
}

} // cpp
} // openpgl