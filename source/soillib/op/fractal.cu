#include <soillib/soillib.hpp>

#include <soillib/op/fractal.hpp>

namespace soil {

namespace {

inline int block(const int64_t elem, const int thread) {
  return int((elem + thread - 1) / thread);
}

//! Standard deviation of one octave of the basis below, measured over a
//! lattice rather than derived: 0.30521, stable to four places from a lattice
//! of four cells upward. Dividing by it turns an amplitude into a standard
//! deviation, which is the quantity octaves actually add in.
constexpr float OCTAVE_STD = 0.30521f;

//! Avalanche of a 32-bit word, murmur3's finalizer. Run once per call on the
//! host, to scatter the seed before the octaves stride off it.
//!
//! A plain multiply will not do here. Scaling the seed by 2654435761 steps it
//! by 0x9e3779b1, and the octaves step by 0x9e3779b9 - eight apart - so one
//! seed's octave sits beside the next seed's neighbouring octave, and a single
//! round of mixing is no guarantee the two come out unalike.
unsigned int __mix(unsigned int h){
  h ^= h >> 16; h *= 0x85ebca6bu;
  h ^= h >> 13; h *= 0xc2b2ae35u;
  return h ^ (h >> 16);
}

//! Integer hash of a lattice corner. Deterministic in the seed, so the same
//! parameters give the same field on any device and across runs.
__device__ unsigned int __hash (
  const int x,
  const int y,
  const unsigned int seed
){
  unsigned int h = seed + (unsigned int)(x) * 374761393u
                        + (unsigned int)(y) * 668265263u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return h ^ (h >> 16);
}

//! Gradient noise at a point, on the unit lattice.
__device__ float __gradient_noise (
  const float x,
  const float y,
  const unsigned int seed
){

  const float fx = floorf(x), fy = floorf(y);
  const int ix = int(fx), iy = int(fy);
  const float tx = x - fx, ty = y - fy;

  float dot[4];
  for(int k = 0; k < 4; ++k){
    const int cx = ix + (k & 1), cy = iy + (k >> 1);
    const float angle = float(__hash(cx, cy, seed))
                      * (6.283185307179586f / 4294967296.0f);
    float sa, ca;
    __sincosf(angle, &sa, &ca);
    dot[k] = ca * (tx - float(k & 1)) + sa * (ty - float(k >> 1));
  }

  // Quintic fade, whose first and second derivatives vanish at the lattice:
  // with a cubic the second derivative jumps there and the seams show up in
  // anything that reads curvature, which a surface normal does.
  const float u = tx * tx * tx * (tx * (tx * 6.0f - 15.0f) + 10.0f);
  const float v = ty * ty * ty * (ty * (ty * 6.0f - 15.0f) + 10.0f);

  const float lo = dot[0] + u * (dot[1] - dot[0]);
  const float hi = dot[2] + u * (dot[3] - dot[2]);

  // Unit gradients bound one octave at sqrt(2)/2, so this lands it on +-1.
  return 1.4142135623730951f * (lo + v * (hi - lo));

}

}

//! Fractal noise over a prescribed spectrum.
__global__ void __noise_fractal (
  silt::tensor_t<float> field,
  const silt::vec2 period,
  const spectrum_t spectrum,
  const float lacunarity,
  const float warp,
  const unsigned int seed,
  const float norm,
  const silt::shape shape
){

  const int64_t n = int64_t(blockIdx.x) * int64_t(blockDim.x) + int64_t(threadIdx.x);
  if(n >= shape.elem())
    return;

  const silt::ivec2 pos = shape.unflatten(n);
  float x = (float(pos.x) + 0.5f) / period.x;
  float y = (float(pos.y) + 0.5f) / period.y;

  // A displacement read off the same lattice, which is what turns the smooth
  // ridges of plain octave noise into something that folds back on itself.
  if(warp != 0.0f){
    const float wx = __gradient_noise(x, y, seed ^ 0x5bd1e995u);
    const float wy = __gradient_noise(x, y, seed ^ 0x1b873593u);
    x += warp * wx / period.x;
    y += warp * wy / period.y;
  }

  // The frequency progression is geometric and the amplitude is read: that
  // split is what makes the spectrum arbitrary. An octave given a zero
  // amplitude still costs its evaluation, which is what keeps the hashes of
  // the octaves above it where they were - a spectrum edited to a notch has
  // to leave the rest of the field alone.
  float sum = 0.0f;
  for(int octave = 0; octave < spectrum.octaves; ++octave){
    sum += spectrum.amplitude[octave]
         * __gradient_noise(x, y, seed + 0x9e3779b9u * (unsigned int)(octave));
    x *= lacunarity;
    y *= lacunarity;
  }

  field[n] = sum * norm;

}

//
// Launch Functions
//

spectrum_t spectrum_power (
  const int octaves,
  const float hurst,
  const float lacunarity
){

  spectrum_t spectrum;
  spectrum.octaves = (octaves < 1) ? 1
                   : (octaves > spectrum_t::MAX) ? spectrum_t::MAX : octaves;

  const float step = fmaxf(lacunarity, 1.0f + 1e-6f);
  const float gain = powf(step, -hurst);

  float amplitude = 1.0f;
  for(int octave = 0; octave < spectrum.octaves; ++octave){
    spectrum.amplitude[octave] = amplitude;
    amplitude *= gain;
  }

  return spectrum;

}

silt::tensor_t<float> noise_fractal (
  const silt::shape shape,
  const silt::vec2 period,
  const spectrum_t spectrum,
  const float lacunarity,
  const float warp,
  const int seed
){

  silt::tensor_t<float> field(shape, silt::host_t::GPU);

  spectrum_t held = spectrum;
  if(held.octaves > spectrum_t::MAX)
    held.octaves = spectrum_t::MAX;
  if(held.octaves < 1){
    // No spectrum is not an error: it is a field of nothing, which is what a
    // curve dragged flat to zero asks for.
    held.octaves = 1;
    held.amplitude[0] = 0.0f;
  }

  // Octaves add in variance, so the divisor is the root of the summed
  // squares. A spectrum of all zeros divides by nothing.
  float power = 0.0f;
  for(int octave = 0; octave < held.octaves; ++octave)
    power += held.amplitude[octave] * held.amplitude[octave];
  const float norm = (power > 0.0f)
                   ? (1.0f / (OCTAVE_STD * sqrtf(power))) : 1.0f;

  const silt::vec2 wave = silt::vec2(fmaxf(period.x, 1e-3f),
                                     fmaxf(period.y, 1e-3f));

  __noise_fractal<<<block(shape.elem(), 512), 512>>>(
    field, wave, held, fmaxf(lacunarity, 1.0f + 1e-6f), warp,
    __mix((unsigned int)(seed)), norm, shape
  );
  gpuErrchk(cudaGetLastError());

  return field;

}

} // end of namespace soil
