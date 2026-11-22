#pragma once

#include <soillib/soillib.hpp>

#include <silt/core/types.hpp>
#include <silt/core/shape.hpp>
#include <silt/core/tensor.hpp>

namespace soil {

//! Per-octave amplitude spectrum, coarsest octave first.
//!
//! The amplitudes are ARBITRARY and not a law: a decay is one spectrum among
//! many, and a band-limited or notched one - weight on the coarse and the fine
//! octaves and none in between - is as valid and cannot be written as an
//! exponent. Composing the spectrum is the caller's business, which is what
//! lets a curve the user drew drive it directly.
//!
//! Passed BY VALUE. The launcher has to read the amplitudes on the host anyway
//! to normalize by their power, so a device buffer would be copied straight
//! back; and by value the octaves ride in as a kernel parameter with nothing
//! for the caller to own or free.
struct spectrum_t {

  //! A frequency ratio of 2^32 between the first octave and the last. Nothing
  //! on a grid asks for more, and the bound is what keeps this a parameter.
  static constexpr int MAX = 32;

  float amplitude[MAX] = {};
  int octaves = 0;
};

//! The power-law spectrum, as a convenience: amplitude goes as
//! wavelength**hurst, and one octave divides the wavelength by `lacunarity`,
//! so the per-octave factor is lacunarity**-hurst. 1.0 is self-similar.
//!
//! What comes out is not the whole story, and the caller should know it: a sum
//! of octaves cannot fall off faster than the steepest thing in it, and one
//! octave of this basis carries a power tail of its own measured at -2. Past a
//! hurst of about 1 the REALIZED spectrum stops steepening and the exponent
//! reads as a shift of weight onto the coarse octaves instead. A steeper
//! spectrum than the basis allows needs a narrower basis, not a larger
//! exponent.
spectrum_t spectrum_power (
  const int octaves,
  const float hurst = 1.0f,
  const float lacunarity = 2.0f
);

//! Fractal noise over a prescribed amplitude spectrum, built on the device.
//!
//! `period` is the first octave's lattice, in cells, per axis. Each octave
//! after it divides that by `lacunarity`: the FREQUENCIES stay geometric,
//! which is what makes them octaves, and only the amplitudes come from the
//! spectrum.
//!
//! The basis is gradient noise whose corner gradients are unit vectors at a
//! hashed ANGLE rather than picks from a small table, so the field has no
//! preferred direction - a table of eight leaves its axes visible once the
//! octaves stack up - and the fade is quintic, so the second derivative does
//! not jump at the lattice and the seams stay out of anything that reads
//! curvature, which a surface normal does.
//!
//! `warp` displaces the sample point by a second field of the same noise, in
//! cells, which FOLDS the octaves rather than adding to them; zero leaves it
//! off. Applied at the coarsest scale only, so it moves features rather than
//! roughening them.
//!
//! The result is scaled to UNIT VARIANCE rather than to a fixed range, so
//! adding an octave does not restate the contrast of the whole field. Octaves
//! of independent noise add in variance, not in amplitude, so the divisor is
//! the root of the spectrum's summed squares: dividing by the summed
//! amplitudes instead would quieten the field every time one more octave was
//! asked for. Map it with silt's own min/max reduction when an exact range is
//! wanted - that reduction runs on the device, so it costs no transfer.
silt::tensor_t<float> noise_fractal (
  const silt::shape shape,
  const silt::vec2 period,
  const spectrum_t spectrum,
  const float lacunarity = 2.0f,
  const float warp = 0.0f,
  const int seed = 0
);

} // end of namespace soil
