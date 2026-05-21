// Copyright 2026 (additions for the device-trainer proposal).
// SPDX-License-Identifier: Apache-2.0
//
// Device-callable kd-tree mutation primitives for the trainer.
//
// This header provides the atomic-bump allocator + split-a-leaf
// operation that the M9.3 device trainer uses to grow the kd-tree
// in place inside a v1.1 snapshot buffer. The CPU branch is what
// the standalone tests run (single-threaded, regular addition for
// "atomic"); a CTA-cooperative kernel using `atomicAdd` lives in a
// future GPU-side wrapper.
//
// Algorithm (one CTA per leaf decides to split):
//
//   1. Atomically allocate two consecutive kd-node slots from the
//      node free-list counter.
//   2. Atomically allocate ONE new leaf slot (for the right child).
//      The LEFT child reuses the existing leaf's data index — this
//      keeps its mixture + suff-stats in place, no copy. Mirrors
//      the CPU optimization in KDTreePartitionBuilder::updateTreeNode.
//   3. Duplicate the original leaf's leaf_meta + mixture + suff_stats
//      into the new right slot (the right child starts from the same
//      state, both sides will diverge as their per-side samples
//      accumulate next iteration).
//   4. Initialize the two new kd-nodes as leaf-tagged, pointing at
//      the left (= original) and right (= new) data indices.
//   5. **Last**: flip the original kd-node from leaf-tag to inner-tag,
//      writing the split axis + position + left-child-index. This is
//      the visibility commit — any concurrent sampler descent either
//      sees the old leaf-tag (descends to the old mixture, fine) or
//      the new inner-tag (descends to the new children, also fine).
//      There's no torn intermediate state because
//      `split_dim_and_node_idx` is a single 32-bit field and the
//      tag bits flip atomically with the index.
//
// The allocator is in-memory (lives alongside the snapshot buffer
// in scratch device memory), not in the wire format. That keeps the
// wire format readable by samplers that don't know about the trainer
// allocator. A future wire-format addition can fold the live counts
// + capacity into the buffer for serializability if needed.
//
// Header-only. C++14-compatible.

#ifndef OPENPGL_DEVICE_TRAIN_TREE_MUTATE_H
#define OPENPGL_DEVICE_TRAIN_TREE_MUTATE_H

#include "../device_format/pgl_device_format.h"
#include "../device_query/pgl_device_attrs.h"
#include "pgl_device_train_snapshot.h"

#include <stdint.h>

namespace openpgl {
namespace device {
namespace train {

/* ---------------------------------------------------------------------- */
/* KDNode tag packing (matches openpgl::KDNode in spatial/kdtree/KDTree.h) */
/* ---------------------------------------------------------------------- */

/** Tag values stored in the top 2 bits of `split_dim_and_node_idx`.
 *  Match `openpgl::KDNode::EType`. */
#define PGL_DEVICE_KDNODE_TAG_SPLIT_X 0u
#define PGL_DEVICE_KDNODE_TAG_SPLIT_Y 1u
#define PGL_DEVICE_KDNODE_TAG_SPLIT_Z 2u
#define PGL_DEVICE_KDNODE_TAG_LEAF    3u

#define PGL_DEVICE_KDNODE_TAG_MASK    0xC0000000u
#define PGL_DEVICE_KDNODE_INDEX_MASK  0x3FFFFFFFu

OPENPGL_DEVICE_INLINE uint32_t kdnode_pack_inner(uint8_t axis, uint32_t left_child_idx)
{
    return ((uint32_t)axis << 30) | (left_child_idx & PGL_DEVICE_KDNODE_INDEX_MASK);
}

OPENPGL_DEVICE_INLINE uint32_t kdnode_pack_leaf(uint32_t data_idx)
{
    return (PGL_DEVICE_KDNODE_TAG_LEAF << 30) | (data_idx & PGL_DEVICE_KDNODE_INDEX_MASK);
}

OPENPGL_DEVICE_INLINE uint32_t kdnode_tag(uint32_t packed)
{
    return packed >> 30;
}

OPENPGL_DEVICE_INLINE uint32_t kdnode_index(uint32_t packed)
{
    return packed & PGL_DEVICE_KDNODE_INDEX_MASK;
}

OPENPGL_DEVICE_INLINE bool kdnode_is_leaf(uint32_t packed)
{
    return kdnode_tag(packed) == PGL_DEVICE_KDNODE_TAG_LEAF;
}

/* ---------------------------------------------------------------------- */
/* TreeAllocator                                                          */
/* ---------------------------------------------------------------------- */

/**
 * In-memory allocator state for the device trainer. Lives in device
 * global memory alongside the v1.1 snapshot buffer; not part of the
 * wire format.
 *
 * Initialize at iteration start with:
 *   - `*_node_count` = current `hdr->num_*_kdtree_nodes`
 *   - `*_leaf_count` = current `hdr->num_*_leaves`
 *   - `*_node_capacity` / `*_leaf_capacity` = whatever the trainer
 *     pre-allocated for the snapshot buffer (must be ≥ the live counts).
 *
 * During the iteration's mutation phase, `split_surface_leaf` /
 * `split_volume_leaf` atomically bump the counts as they allocate
 * fresh slots. After the mutation phase, the trainer commits the
 * counts back into the snapshot header so the sampler sees the new
 * tree on the next render iteration.
 *
 * If allocation hits capacity mid-mutation, the split is silently
 * skipped (`split_*_leaf` returns false). Degrades quality
 * (fewer-than-ideal leaves), doesn't corrupt.
 */
struct TreeAllocator
{
    uint32_t surface_node_capacity;
    uint32_t surface_leaf_capacity;
    uint32_t volume_node_capacity;
    uint32_t volume_leaf_capacity;

    uint32_t surface_node_count;
    uint32_t surface_leaf_count;
    uint32_t volume_node_count;
    uint32_t volume_leaf_count;
};

/**
 * Result of attempting an N-slot allocation. `ok == false` means the
 * allocator was at or past capacity; the caller skips the operation.
 */
struct AllocResult
{
    uint32_t first_idx;
    bool ok;
};

/* On the CPU branch (single-threaded standalone tests) we use plain
 * pre-increment; on a real GPU kernel the same call site uses
 * `atomicAdd`. Both produce the same logical result — a unique
 * starting index for the N-slot allocation. */
OPENPGL_DEVICE_INLINE uint32_t pgl_atomic_add_u32(uint32_t* p, uint32_t n)
{
#if defined(__CUDA_ARCH__)
    return atomicAdd(p, n);
#else
    const uint32_t old = *p;
    *p = old + n;
    return old;
#endif
}

OPENPGL_DEVICE_INLINE AllocResult alloc_surface_node_pair(TreeAllocator* a)
{
    AllocResult r;
    const uint32_t first = pgl_atomic_add_u32(&a->surface_node_count, 2u);
    if (first + 2u > a->surface_node_capacity) {
        /* Rollback. With multiple threads racing, this may "leak" a few
         * slots if a concurrent allocator also rolled back at the same
         * time; the next iteration's reset zeroes the counter. */
        pgl_atomic_add_u32(&a->surface_node_count, (uint32_t)-2);
        r.first_idx = 0u;
        r.ok = false;
        return r;
    }
    r.first_idx = first;
    r.ok = true;
    return r;
}

OPENPGL_DEVICE_INLINE AllocResult alloc_surface_leaf(TreeAllocator* a)
{
    AllocResult r;
    const uint32_t first = pgl_atomic_add_u32(&a->surface_leaf_count, 1u);
    if (first + 1u > a->surface_leaf_capacity) {
        pgl_atomic_add_u32(&a->surface_leaf_count, (uint32_t)-1);
        r.first_idx = 0u;
        r.ok = false;
        return r;
    }
    r.first_idx = first;
    r.ok = true;
    return r;
}

OPENPGL_DEVICE_INLINE AllocResult alloc_volume_node_pair(TreeAllocator* a)
{
    AllocResult r;
    const uint32_t first = pgl_atomic_add_u32(&a->volume_node_count, 2u);
    if (first + 2u > a->volume_node_capacity) {
        pgl_atomic_add_u32(&a->volume_node_count, (uint32_t)-2);
        r.first_idx = 0u;
        r.ok = false;
        return r;
    }
    r.first_idx = first;
    r.ok = true;
    return r;
}

OPENPGL_DEVICE_INLINE AllocResult alloc_volume_leaf(TreeAllocator* a)
{
    AllocResult r;
    const uint32_t first = pgl_atomic_add_u32(&a->volume_leaf_count, 1u);
    if (first + 1u > a->volume_leaf_capacity) {
        pgl_atomic_add_u32(&a->volume_leaf_count, (uint32_t)-1);
        r.first_idx = 0u;
        r.ok = false;
        return r;
    }
    r.first_idx = first;
    r.ok = true;
    return r;
}

/* ---------------------------------------------------------------------- */
/* Leaf duplication                                                       */
/* ---------------------------------------------------------------------- */

/**
 * Copy a leaf-meta record from `src_leaf_idx` to `dst_leaf_idx` in the
 * same section. Preserves pivot_position; resets sample_count to 0 (the
 * new leaf hasn't seen any samples in its own range yet); copies flags.
 */
OPENPGL_DEVICE_INLINE void duplicate_leaf_meta(const pgl_device_field_header* hdr,
                                               uint8_t* buffer,
                                               uint32_t section_offset,
                                               uint32_t src_leaf_idx,
                                               uint32_t dst_leaf_idx)
{
    pgl_device_leaf_meta* metas = reinterpret_cast<pgl_device_leaf_meta*>(
        buffer + section_offset);
    pgl_device_leaf_meta dst = metas[src_leaf_idx];
    dst.mixture_index = dst_leaf_idx;
    dst.sample_count = 0u;
    metas[dst_leaf_idx] = dst;
}

/**
 * Copy a leaf's mixture record from `src_leaf_idx` to `dst_leaf_idx`.
 * The new leaf starts from the same lobes as the original — both sides
 * will diverge as the trainer's EM updates each one with its own samples
 * over subsequent iterations.
 */
OPENPGL_DEVICE_INLINE void duplicate_mixture(const pgl_device_field_header* hdr,
                                             uint8_t* buffer,
                                             uint32_t section_offset,
                                             uint32_t src_leaf_idx,
                                             uint32_t dst_leaf_idx)
{
    const uint32_t stride = snapshot_mixture_stride(hdr);
    uint8_t* dst = buffer + section_offset + dst_leaf_idx * stride;
    const uint8_t* src = buffer + section_offset + src_leaf_idx * stride;
    for (uint32_t b = 0; b < stride; ++b) dst[b] = src[b];
}

/**
 * Copy a leaf's suff-stats record (only meaningful when the snapshot
 * has a v1.1 suff-stats section). Same "duplicate then diverge"
 * pattern as `duplicate_mixture`. The caller is responsible for
 * applying any per-side decay to the stats afterward (the CPU trainer
 * does `decay(decayOnSpatialSplit=0.25)` after splitting).
 */
OPENPGL_DEVICE_INLINE void duplicate_suff_stats(const pgl_device_field_header* hdr,
                                                uint8_t* buffer,
                                                uint32_t section_offset,
                                                uint32_t src_leaf_idx,
                                                uint32_t dst_leaf_idx)
{
    const uint32_t stride = snapshot_suff_stats_stride(hdr);
    uint8_t* dst = buffer + section_offset + dst_leaf_idx * stride;
    const uint8_t* src = buffer + section_offset + src_leaf_idx * stride;
    for (uint32_t b = 0; b < stride; ++b) dst[b] = src[b];
}

/**
 * Decay all sufficient-stats accumulators for a leaf by `alpha`.
 * Matches CPU `SufficientStatistics::decay(alpha)`. Used after a
 * spatial split so the freshly-divided sides don't keep their full
 * pre-split history weight.
 */
OPENPGL_DEVICE_INLINE void decay_suff_stats(const pgl_device_field_header* hdr,
                                            uint8_t* buffer,
                                            uint32_t section_offset,
                                            uint32_t leaf_idx,
                                            float alpha)
{
    pgl_device_pavmm_suff_stats* s =
        snapshot_suff_stats_at(hdr, buffer, section_offset, leaf_idx);
    s->num_samples *= alpha;
    s->overall_num_samples *= alpha;
    s->sum_weights *= alpha;
    pgl_device_pavmm_lobe_stats* lobes = snapshot_lobe_stats(s);
    for (uint32_t k = 0; k < hdr->max_components; ++k) {
        lobes[k].sum_dir[0]  *= alpha;
        lobes[k].sum_dir[1]  *= alpha;
        lobes[k].sum_dir[2]  *= alpha;
        lobes[k].sum_weight  *= alpha;
    }
}

/* ---------------------------------------------------------------------- */
/* Split-leaf primitive                                                   */
/* ---------------------------------------------------------------------- */

/**
 * Configuration for splitting a single leaf. The caller (per-leaf
 * decide-to-split logic) packages the split decision into this struct
 * and hands it to the primitive.
 */
struct SplitRequest
{
    uint32_t parent_kd_idx;  /* current kd-node index of the leaf to split */
    uint32_t leaf_idx;       /* current leaf-data index — becomes left child */
    uint8_t  axis;           /* PGL_DEVICE_KDNODE_TAG_SPLIT_{X,Y,Z} */
    float    position;       /* split plane position along `axis` */
    float    stats_decay;    /* alpha for the post-split suff-stats decay
                              * (CPU uses 0.25 via decayOnSpatialSplit);
                              * 1.0 means no decay. */
};

/**
 * Outcome of a split attempt. `ok == true` means the tree was mutated;
 * `right_leaf_idx` is the index of the freshly-allocated right child's
 * leaf data; `right_kd_idx` and `left_kd_idx` are the new kd-node
 * indices (parent_kd_idx is recycled as the inner node). `ok == false`
 * means allocator hit capacity and nothing was mutated.
 */
struct SplitResult
{
    bool     ok;
    uint32_t left_kd_idx;
    uint32_t right_kd_idx;
    uint32_t right_leaf_idx;
};

/**
 * Split a surface leaf in place. See file-header comment for the
 * algorithm. The snapshot's v1.1 suff-stats section (if present) is
 * also duplicated + per-side-decayed; pass `req.stats_decay = 1.0` to
 * skip the decay.
 *
 * The snapshot header's `num_surface_kdtree_nodes` /
 * `num_surface_leaves` are NOT updated by this call — the caller is
 * expected to commit the trainer's `TreeAllocator` counts back into
 * the header after the iteration's mutation phase completes. Keeping
 * the header in lockstep with the allocator only at commit time
 * means a sampler that reads the buffer mid-mutation sees the
 * pre-iteration tree, not a partial growing tree.
 */
OPENPGL_DEVICE_INLINE SplitResult split_surface_leaf(const pgl_device_field_header* hdr,
                                                     uint8_t* buffer,
                                                     TreeAllocator* alloc,
                                                     const SplitRequest* req)
{
    SplitResult R;
    R.ok = false;

    AllocResult nodes = alloc_surface_node_pair(alloc);
    if (!nodes.ok) return R;
    AllocResult leaf = alloc_surface_leaf(alloc);
    if (!leaf.ok) {
        /* Rollback the node-pair allocation. Same race caveat as in
         * alloc_*_pair: counter may temporarily reflect leaked slots if
         * another thread allocated past us, but the iteration-end
         * reset cleans up. */
        pgl_atomic_add_u32(&alloc->surface_node_count, (uint32_t)-2);
        return R;
    }

    pgl_device_kdtree_node* nodes_arr = reinterpret_cast<pgl_device_kdtree_node*>(
        buffer + hdr->offset_surface_kdtree_nodes);

    /* Duplicate the original leaf's data into the freshly-allocated
     * right slot. */
    duplicate_leaf_meta(hdr, buffer, hdr->offset_surface_leaf_meta,
                        req->leaf_idx, leaf.first_idx);
    duplicate_mixture(hdr, buffer, hdr->offset_surface_mixtures,
                      req->leaf_idx, leaf.first_idx);
    if (hdr->offset_surface_suff_stats != 0u) {
        duplicate_suff_stats(hdr, buffer, hdr->offset_surface_suff_stats,
                             req->leaf_idx, leaf.first_idx);
        /* Apply per-side decay to both the original (now left) and the
         * new (right) leaves' sufficient stats. CPU's
         * decayOnSpatialSplit triggers this via splitFlag during the
         * next updateRegions pass. */
        if (req->stats_decay < 1.0f) {
            decay_suff_stats(hdr, buffer, hdr->offset_surface_suff_stats,
                             req->leaf_idx, req->stats_decay);
            decay_suff_stats(hdr, buffer, hdr->offset_surface_suff_stats,
                             leaf.first_idx, req->stats_decay);
        }
    }

    /* Initialize the two new kd-nodes as leaves pointing at the left
     * (= original) and right (= new) data indices. Order doesn't
     * matter for visibility — only the parent flip (below) commits.  */
    const uint32_t left_kd  = nodes.first_idx;
    const uint32_t right_kd = nodes.first_idx + 1u;
    nodes_arr[left_kd].split_position = 0.f;
    nodes_arr[left_kd].split_dim_and_node_idx = kdnode_pack_leaf(req->leaf_idx);
    nodes_arr[right_kd].split_position = 0.f;
    nodes_arr[right_kd].split_dim_and_node_idx = kdnode_pack_leaf(leaf.first_idx);

    /* VISIBILITY COMMIT: flip the original kd-node from leaf-tag to
     * inner-tag in a single 32-bit store. Any sampler descent across
     * this store either sees the old leaf-tag (and descends to the
     * old mixture) or the new inner-tag (and descends to the two new
     * children, which point at the same old mixture and a copy).
     * Both states yield a valid PDF. */
    nodes_arr[req->parent_kd_idx].split_position = req->position;
    nodes_arr[req->parent_kd_idx].split_dim_and_node_idx =
        kdnode_pack_inner(req->axis, left_kd);

    R.ok = true;
    R.left_kd_idx = left_kd;
    R.right_kd_idx = right_kd;
    R.right_leaf_idx = leaf.first_idx;
    return R;
}

/// Volume-tree equivalent of `split_surface_leaf`.
OPENPGL_DEVICE_INLINE SplitResult split_volume_leaf(const pgl_device_field_header* hdr,
                                                    uint8_t* buffer,
                                                    TreeAllocator* alloc,
                                                    const SplitRequest* req)
{
    SplitResult R;
    R.ok = false;

    AllocResult nodes = alloc_volume_node_pair(alloc);
    if (!nodes.ok) return R;
    AllocResult leaf = alloc_volume_leaf(alloc);
    if (!leaf.ok) {
        pgl_atomic_add_u32(&alloc->volume_node_count, (uint32_t)-2);
        return R;
    }

    pgl_device_kdtree_node* nodes_arr = reinterpret_cast<pgl_device_kdtree_node*>(
        buffer + hdr->offset_volume_kdtree_nodes);

    duplicate_leaf_meta(hdr, buffer, hdr->offset_volume_leaf_meta,
                        req->leaf_idx, leaf.first_idx);
    duplicate_mixture(hdr, buffer, hdr->offset_volume_mixtures,
                      req->leaf_idx, leaf.first_idx);
    if (hdr->offset_volume_suff_stats != 0u) {
        duplicate_suff_stats(hdr, buffer, hdr->offset_volume_suff_stats,
                             req->leaf_idx, leaf.first_idx);
        if (req->stats_decay < 1.0f) {
            decay_suff_stats(hdr, buffer, hdr->offset_volume_suff_stats,
                             req->leaf_idx, req->stats_decay);
            decay_suff_stats(hdr, buffer, hdr->offset_volume_suff_stats,
                             leaf.first_idx, req->stats_decay);
        }
    }

    const uint32_t left_kd  = nodes.first_idx;
    const uint32_t right_kd = nodes.first_idx + 1u;
    nodes_arr[left_kd].split_position = 0.f;
    nodes_arr[left_kd].split_dim_and_node_idx = kdnode_pack_leaf(req->leaf_idx);
    nodes_arr[right_kd].split_position = 0.f;
    nodes_arr[right_kd].split_dim_and_node_idx = kdnode_pack_leaf(leaf.first_idx);

    nodes_arr[req->parent_kd_idx].split_position = req->position;
    nodes_arr[req->parent_kd_idx].split_dim_and_node_idx =
        kdnode_pack_inner(req->axis, left_kd);

    R.ok = true;
    R.left_kd_idx = left_kd;
    R.right_kd_idx = right_kd;
    R.right_leaf_idx = leaf.first_idx;
    return R;
}

/* ---------------------------------------------------------------------- */
/* Commit                                                                 */
/* ---------------------------------------------------------------------- */

/**
 * Commit the trainer's allocator counts back into the snapshot header.
 * After this call, the v1 device sampler sees the grown tree on its
 * next descent. Should be called exactly once at the end of each
 * training iteration's mutation phase, AFTER all `split_*_leaf` calls
 * have completed (in a real GPU pipeline this is a host-driven
 * single-thread kernel or a host-side write following a stream sync).
 */
OPENPGL_DEVICE_INLINE void commit_allocator(pgl_device_field_header* hdr,
                                            const TreeAllocator* alloc)
{
    hdr->num_surface_kdtree_nodes = alloc->surface_node_count;
    hdr->num_surface_leaves       = alloc->surface_leaf_count;
    hdr->num_volume_kdtree_nodes  = alloc->volume_node_count;
    hdr->num_volume_leaves        = alloc->volume_leaf_count;
}

/// Initialize an allocator from a snapshot's current counts + a caller-
/// chosen capacity budget. Caller is responsible for having sized the
/// snapshot buffer to hold the capacity-sized sections (the M9.3 device
/// trainer pre-allocates with a worst-case-growth budget at startup).
OPENPGL_DEVICE_INLINE void init_allocator(TreeAllocator* alloc,
                                          const pgl_device_field_header* hdr,
                                          uint32_t surface_node_capacity,
                                          uint32_t surface_leaf_capacity,
                                          uint32_t volume_node_capacity,
                                          uint32_t volume_leaf_capacity)
{
    alloc->surface_node_capacity = surface_node_capacity;
    alloc->surface_leaf_capacity = surface_leaf_capacity;
    alloc->volume_node_capacity  = volume_node_capacity;
    alloc->volume_leaf_capacity  = volume_leaf_capacity;

    alloc->surface_node_count = hdr->num_surface_kdtree_nodes;
    alloc->surface_leaf_count = hdr->num_surface_leaves;
    alloc->volume_node_count  = hdr->num_volume_kdtree_nodes;
    alloc->volume_leaf_count  = hdr->num_volume_leaves;
}

}  // namespace train
}  // namespace device
}  // namespace openpgl

#endif  /* OPENPGL_DEVICE_TRAIN_TREE_MUTATE_H */
