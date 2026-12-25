#pragma once

#include <cuda_runtime.h>
#include <cstdint>

template <typename scalar_t>
void rcLoadForwardSmallNetsLauncher(
    const int32_t* small_net_ids, int32_t num_small_nets,
    const int32_t* pin_start, const int32_t* pin_to,
    const int32_t* topo_sort, const int32_t* topo_sort_start,
    int32_t num_nodes, int32_t num_edges, int32_t topo_len,
    scalar_t* load, cudaStream_t stream);

template <typename scalar_t>
void rcLoadBackwardSmallNetsLauncher(
    const int32_t* small_net_ids, int32_t num_small_nets,
    const int32_t* pin_start, const int32_t* pin_to,
    const int32_t* topo_sort, const int32_t* topo_sort_start,
    int32_t num_nodes, int32_t num_edges, int32_t topo_len,
    scalar_t* grad_cap, cudaStream_t stream);

template <typename scalar_t>
void rcTreeAffineForwardSmallNetsLauncher(
    const int32_t* small_net_ids, int32_t num_small_nets,
    const scalar_t* res, const scalar_t* weight,
    const int32_t* pin_fa, const int32_t* topo_sort,
    const int32_t* topo_sort_start, int32_t num_nodes, int32_t topo_len,
    scalar_t* out, cudaStream_t stream);

template <typename scalar_t>
void rcTreeAffineBackwardSmallNetsLauncher(
    const int32_t* small_net_ids, int32_t num_small_nets,
    const int32_t* pin_fa, const int32_t* topo_sort,
    const int32_t* topo_sort_start, int32_t num_nodes, int32_t topo_len,
    scalar_t* accum_grad, cudaStream_t stream);

template <typename scalar_t>
void rcTreePushUpLevelLauncher(
    const int32_t* level_nodes, int32_t count,
    const int32_t* parent, int32_t num_nodes, scalar_t* values, cudaStream_t stream);

template <typename scalar_t>
void rcTreePushDownAccumLauncher(
    const int32_t* level_nodes, int32_t count,
    const int32_t* parent, int32_t num_nodes, scalar_t* values, cudaStream_t stream);

template <typename scalar_t>
void rcTreeAffineForwardLevelLauncher(
    const int32_t* level_nodes, int32_t count,
    const scalar_t* res, const scalar_t* weight, const int32_t* pin_fa,
    int32_t num_nodes, scalar_t* out, cudaStream_t stream);

template <typename scalar_t>
void rcTreeAffineBackwardGradsLauncher(
    int32_t num_nodes, const scalar_t* accum_grad, const scalar_t* res,
    const scalar_t* weight, const int32_t* pin_fa,
    scalar_t* grad_res, scalar_t* grad_weight, cudaStream_t stream);

template <typename scalar_t>
void rcMulVecLauncher(
    int32_t n, const scalar_t* a, const scalar_t* b,
    scalar_t* out, cudaStream_t stream);

template <typename scalar_t>
void rcMulVecTopoLauncher(
    int32_t topo_len, const int32_t* topo_sort, int32_t num_nodes,
    const scalar_t* a, const scalar_t* b, scalar_t* out, cudaStream_t stream);

template <typename scalar_t>
void rcLdelayBackwardGradsLauncher(
    int32_t num_nodes, const scalar_t* accum_grad, const scalar_t* cap,
    const scalar_t* delay, scalar_t* grad_cap, scalar_t* grad_delay,
    cudaStream_t stream);
