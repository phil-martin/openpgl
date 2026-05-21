// Copyright 2021 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef __cplusplus
#include <cstdint>
#include <cstdlib>
#else
#include <stdint.h>
#include <stdlib.h>
#endif

#include "common.h"
#include "config.h"
#include "samplestorage.h"
#include "region.h"
#include "surfacesamplingdistribution.h"
#include "volumesamplingdistribution.h"
#include "fieldstatistics.h"

#ifdef __cplusplus
extern "C" {
#endif


#ifdef __cplusplus
struct Field;
#else
typedef ManagedObject Field;
#endif


typedef Field *PGLField;

OPENPGL_CORE_INTERFACE void pglReleaseField(PGLField field);

OPENPGL_CORE_INTERFACE bool pglFieldStoreToFile(PGLField field, const char* fieldFileName);

OPENPGL_CORE_INTERFACE size_t pglFieldGetIteration(PGLField field);

OPENPGL_CORE_INTERFACE void pglFieldSetSceneBounds(PGLField field, pgl_box3f bounds);

OPENPGL_CORE_INTERFACE pgl_box3f pglFieldGetSceneBounds(PGLField field);

//OPENPGL_CORE_INTERFACE pgl_box3f pglFieldGetSceneBounds(PGLField field);

OPENPGL_CORE_INTERFACE void pglFieldUpdate(PGLField field, PGLSampleStorage sampleStorage);

OPENPGL_CORE_INTERFACE void pglFieldUpdateSurface(PGLField field, PGLSampleStorage sampleStorage);

OPENPGL_CORE_INTERFACE void pglFieldUpdateVolume(PGLField field, PGLSampleStorage sampleStorage);

OPENPGL_CORE_INTERFACE void pglFieldReset(PGLField field);

OPENPGL_CORE_INTERFACE PGLSurfaceSamplingDistribution pglFieldNewSurfaceSamplingDistribution(PGLField field);

OPENPGL_CORE_INTERFACE bool pglFieldInitSurfaceSamplingDistribution(PGLField field, PGLSurfaceSamplingDistribution surfaceSamplingDistribution, pgl_point3f position, float* sample1D);

OPENPGL_CORE_INTERFACE PGLVolumeSamplingDistribution pglFieldNewVolumeSamplingDistribution(PGLField field);

OPENPGL_CORE_INTERFACE bool pglFieldInitVolumeSamplingDistribution(PGLField field, PGLVolumeSamplingDistribution volumeSamplingDistribution, pgl_point3f position, float* sample1D);

OPENPGL_CORE_INTERFACE bool pglFieldValidate(PGLField field);

OPENPGL_CORE_INTERFACE bool pglFieldCompare(PGLField fieldA, PGLField fieldB);

OPENPGL_CORE_INTERFACE PGLFieldStatistics pglFieldGetSurfaceStatistics(PGLField field);

OPENPGL_CORE_INTERFACE PGLFieldStatistics pglFieldGetVolumeStatistics(PGLField field);

/* Device-snapshot API. See `openpgl/device_format/pgl_device_format.h` for
 * the byte layout of the snapshot. */

/// Returns the number of bytes required to hold a device snapshot of this
/// field, or 0 if the field's directional distribution is not supported by
/// the device backend (currently DQT is unsupported).
/// Like `pglFieldUpdate`, but runs only the kd-tree (spatial structure)
/// pass and skips the per-leaf directional (EM) fitting. Used by the
/// M9.5 device trainer: host mutates the tree topology; device does
/// the EM. Caller is expected to follow this with a directional update
/// step (e.g. via the device-train pipeline + AdoptDeviceTrainedState),
/// otherwise the per-leaf trainingStatistics stay stale from the
/// previous iteration.
OPENPGL_CORE_INTERFACE void pglFieldUpdateSpatialOnly(PGLField field, PGLSampleStorage sampleStorage);

OPENPGL_CORE_INTERFACE size_t pglFieldDeviceSnapshotSize(PGLField field);

/// Writes a device snapshot of this field into `buffer`. Returns the number
/// of bytes written, or 0 on error (null buffer, undersized buffer,
/// unsupported field type).
OPENPGL_CORE_INTERFACE size_t pglFieldDeviceSnapshotWrite(PGLField field, void* buffer, size_t bufferSize);

/// Like `pglFieldDeviceSnapshotSize`, but lets the caller request the v1.1
/// device-trainer layout (additional per-leaf sufficient-statistics
/// sections appended after the v1 sections). `includeSuffStats == 0` is
/// equivalent to `pglFieldDeviceSnapshotSize`.
OPENPGL_CORE_INTERFACE size_t pglFieldDeviceSnapshotSizeEx(PGLField field, int includeSuffStats);

/// Like `pglFieldDeviceSnapshotWrite`, but emits the v1.1 device-trainer
/// layout when `includeSuffStats != 0`. The buffer size must match what
/// `pglFieldDeviceSnapshotSizeEx` returned for the same value of
/// `includeSuffStats`.
OPENPGL_CORE_INTERFACE size_t pglFieldDeviceSnapshotWriteEx(PGLField field, void* buffer, size_t bufferSize, int includeSuffStats);

/// Inverse of `pglFieldDeviceSnapshotWrite[Ex]` — reads a v1.x device
/// snapshot back into the live `Field`'s per-leaf state. Used by the
/// M9.5 device trainer to land device-side mutations back into the host
/// Field. Returns 1 on success, 0 on failure (bad magic/version,
/// undersized buffer, leaf-count mismatch with the live field).
OPENPGL_CORE_INTERFACE int pglFieldAdoptDeviceTrainedState(PGLField field, const void* buffer, size_t bufferSize);

#ifdef __cplusplus
}  // extern "C"
#endif
