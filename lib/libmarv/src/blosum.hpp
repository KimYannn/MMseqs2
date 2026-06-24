#ifndef BLOSUM_HPP
#define BLOSUM_HPP

#include "types.hpp"
#include "util.cuh"
#include <array>
#include <string>
#include <vector>
#include <cstdint>

namespace cudasw4{

#ifdef __CUDACC__

#include <cuda_fp16.h>

extern __constant__ std::int8_t deviceBlosum[25*25];
extern __constant__ int deviceBlosumDim;
extern __constant__ int deviceBlosumDimSquared;
// Precomputed __half2 expansion: [query][21*s0+s1] = {score(q,s0), score(q,s1)}
// Used by gapless kernel to avoid per-block int8→half2 conversion overhead.
extern __constant__ __half2 deviceBlosum_h2[21][21*21];

#endif

extern std::int8_t hostBlosum[25*25];
extern int hostBlosumDim;
extern int hostBlosumDimSquared;

//set host and device global blosum variables
void setProgramWideBlosum(BlosumType blosumType, const std::vector<int>& deviceIds);

} //namespace cudasw4

#endif