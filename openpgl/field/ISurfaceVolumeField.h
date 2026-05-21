// Copyright 2020 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../data/SampleDataStorage.h"
#include "../directional/ISurfaceSamplingDistribution.h"
#include "../directional/IVolumeSamplingDistribution.h"


namespace openpgl
{

struct FieldStatistics;

struct ISurfaceVolumeField
{

    using SampleContainer = SampleDataStorage::SampleDataContainer;

    virtual ~ISurfaceVolumeField(){};

    virtual ISurfaceSamplingDistribution* newSurfaceSamplingDistribution() const = 0;

    virtual bool initSurfaceSamplingDistribution(ISurfaceSamplingDistribution* surfaceSamplingDistribution, const Point3& position, float* sample1D) const = 0;

    virtual IVolumeSamplingDistribution* newVolumeSamplingDistribution() const = 0;

    virtual bool initVolumeSamplingDistribution(IVolumeSamplingDistribution* volumeSamplingDistribution, const Point3& position, float* sample1D) const = 0;

    virtual void setSceneBounds(const openpgl::BBox &sceneBounds) = 0;

    virtual openpgl::BBox getSceneBounds() const = 0;

    virtual void updateField(SampleContainer& samplesSurface, SampleContainer& samplesVolume) = 0;

    virtual void updateFieldSurface(SampleContainer& samplesSurface) = 0;

    virtual void updateFieldVolume(SampleContainer& samplesVolume) = 0;

    /// @brief Spatial-only variant of updateField — runs only the kd-tree
    /// pass and skips per-leaf directional fitting. Used by the M9.5 device
    /// trainer: the host updates the kd-tree topology; the device side
    /// handles the directional update via the snapshot/adopt round-trip.
    virtual void updateFieldSpatialOnly(SampleContainer& samplesSurface,
                                        SampleContainer& samplesVolume) = 0;

    virtual void resetField() = 0;

    virtual PGL_SPATIAL_STRUCTURE_TYPE getSpatialStructureType() const = 0;

    virtual PGL_DIRECTIONAL_DISTRIBUTION_TYPE getDirectionalDistributionType() const = 0;

    virtual size_t getIteration() const = 0;

    virtual void serialize(std::ostream &os) const = 0;

    virtual void deserialize(std::istream &is) = 0;

    virtual bool validate(const bool checkSurface, const bool checkVolume) const = 0;

    virtual void storeToFile(const std::string fieldFileName) const = 0;

    virtual bool operator==(const ISurfaceVolumeField* b) const = 0;

    virtual FieldStatistics* getSurfaceStatistics() const = 0;

    virtual FieldStatistics* getVolumeStatistics() const = 0;

    /// @brief Size in bytes of the on-device wire-format snapshot for this
    /// field. Returns 0 if the field's directional distribution is not yet
    /// supported on the device (currently: DQT). See
    /// `include/openpgl/device_format/pgl_device_format.h` for the byte
    /// layout.
    ///
    /// `includeSuffStats` controls whether the trailing v1.1 per-leaf
    /// sufficient-statistics sections are part of the layout. Default
    /// false matches the v1 (query-only) snapshot Cycles consumes today.
    virtual size_t deviceSnapshotSize(bool includeSuffStats = false) const
    {
        (void)includeSuffStats;
        return 0;
    }

    /// @brief Write the on-device wire-format snapshot for this field into
    /// `buffer`. Returns the number of bytes written, or 0 if (a) the field
    /// is not supported on the device, (b) the buffer is null, or (c) the
    /// buffer is too small (in which case the caller should query
    /// `deviceSnapshotSize` first and retry).
    ///
    /// `includeSuffStats` must match the value passed to the sizing call
    /// that produced `bufferSize`.
    virtual size_t deviceSnapshotWrite(void* buffer, size_t bufferSize,
                                       bool includeSuffStats = false) const
    {
        (void)buffer;
        (void)bufferSize;
        (void)includeSuffStats;
        return 0;
    }

    /// @brief Read a v1.2 device snapshot back into this field's per-leaf
    /// state. Inverse of @ref deviceSnapshotWrite — the M9.5 device
    /// trainer mutates the wire-format buffer on the device side, then
    /// the host calls this to land those mutations into the live CPU
    /// Field. Returns true on success, false if the buffer fails the
    /// header check or its leaf counts don't match this field (tree-
    /// mutation handling is a follow-up).
    virtual bool adoptDeviceTrainedState(const void* buffer, size_t bufferSize)
    {
        (void)buffer;
        (void)bufferSize;
        return false;
    }
};
}
