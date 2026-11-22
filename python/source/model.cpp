#include <soillib/soillib.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
namespace nb = nanobind;

#include <soillib/model/path/erosion.hpp>
#include <soillib/model/graph/graph.hpp>
#include <soillib/model/filter/gaussian.hpp>
#include <soillib/model/path/path.hpp>
#include <soillib/model/spl/spl.hpp>
#include <soillib/model/grad/grad.hpp>
#include <soillib/model/creep/creep.hpp>
#include <soillib/op/cone.hpp>
#include <soillib/op/fractal.hpp>
#include <soillib/op/noise.hpp>
#include <soillib/op/normal.hpp>
#include <soillib/op/resize.hpp>
#include "glm.hpp"

using namespace nb::literals;

void bind_model(nb::module_& module){

//
// Erosion Kernels
//

auto param_t = nb::class_<soil::param_t>(module, "param_t");
param_t.def(nb::init<>());
param_t.def_rw("maxage", &soil::param_t::maxage);
param_t.def_rw("timeStep", &soil::param_t::timeStep);
param_t.def_rw("lrate", &soil::param_t::lrate);

// Boundary / Environmental Conditions
param_t.def_rw("exitSlope", &soil::param_t::exitSlope);
param_t.def_rw("uplift", &soil::param_t::uplift);
param_t.def_rw("rainfall", &soil::param_t::rainfall);
param_t.def_rw("gravity", &soil::param_t::gravity);
param_t.def_rw("evapRate", &soil::param_t::evapRate);

// Erosion Parameters
param_t.def_rw("frictionFactor", &soil::param_t::frictionFactor);
param_t.def_rw("fluvialExponent", &soil::param_t::fluvialExponent);

param_t.def_rw("suspensionRateFluvial", &soil::param_t::suspensionRateFluvial);
param_t.def_rw("depositionRateFluvial", &soil::param_t::depositionRateFluvial);

param_t.def_rw("suspensionRateDebris", &soil::param_t::suspensionRateDebris);
param_t.def_rw("depositionRateDebris", &soil::param_t::depositionRateDebris);
param_t.def_rw("landslideRateDebris", &soil::param_t::landslideRateDebris);

// Material Parameters
param_t.def_rw("critSlopeBedrock", &soil::param_t::critSlopeBedrock);
param_t.def_rw("critSlopeSediment", &soil::param_t::critSlopeSediment);
param_t.def_rw("yieldStress", &soil::param_t::yieldStress);

param_t.def_rw("viscosityWater", &soil::param_t::viscosityWater);
param_t.def_rw("bedShearWater", &soil::param_t::bedShearWater);
param_t.def_rw("densityWater", &soil::param_t::densityWater);

param_t.def_rw("viscosityDebris", &soil::param_t::viscosityDebris);
param_t.def_rw("bedShearDebris", &soil::param_t::bedShearDebris);
param_t.def_rw("densityDebris", &soil::param_t::densityDebris);

param_t.def_rw("force", &soil::param_t::force);

/*
//
// Map Data-Structure
//

auto map_t = nb::class_<soil::map_t>(module, "map_t");
map_t.def(nb::init<silt::shape, silt::vec3>());
map_t.def_ro("scale", &soil::map_t::scale);

map_t.def_prop_rw("height",
[](soil::map_t& map){
  return silt::tensor(map.height);
},[](soil::map_t& map, silt::tensor tensor){
  map.height = tensor.as<float>();
});

map_t.def_prop_rw("sediment",
[](soil::map_t& map){
  return silt::tensor(map.sediment);
},[](soil::map_t& map, silt::tensor tensor){
  map.sediment = tensor.as<float>();
});

map_t.def_prop_rw("uplift",
[](soil::map_t& map){
  return silt::tensor(map.uplift);
},[](soil::map_t& map, silt::tensor tensor){
  map.uplift = tensor.as<float>();
});

map_t.def_prop_rw("rainfall",
[](soil::map_t& map){
  return silt::tensor(map.rainfall);
},[](soil::map_t& map, silt::tensor tensor){
  map.rainfall = tensor.as<float>();
});

//
// Tracking Fields
//

auto data_t = nb::class_<soil::data_t>(module, "data_t");
data_t.def(nb::init<>());
data_t.def(nb::init<const silt::shape>());

data_t.def_prop_rw("discharge",
  [](soil::data_t& model){
    return silt::tensor(model.discharge);
},[](soil::data_t& model, silt::tensor tensor){
    model.discharge = tensor.as<float>();
});

data_t.def_prop_rw("momentum",
  [](soil::data_t& model){
    return silt::tensor(model.momentum);
},[](soil::data_t& model, silt::tensor tensor){
    model.momentum = tensor.as<float>();
});

data_t.def_prop_rw("mass",
  [](soil::data_t& model){
    return silt::tensor(model.mass);
},[](soil::data_t& model, silt::tensor tensor){
    model.mass = tensor.as<float>();
});

data_t.def_prop_rw("debris",
  [](soil::data_t& model){
    return silt::tensor(model.debris);
},[](soil::data_t& model, silt::tensor tensor){
    model.debris = tensor.as<float>();
});

data_t.def_prop_rw("debris_momentum",
  [](soil::data_t& model){
    return silt::tensor(model.debris_momentum);
},[](soil::data_t& model, silt::tensor tensor){
    model.debris_momentum = tensor.as<float>();
});

//module.def("erode", soil::erode);
*/

// note: consider how to implement this deferred using the nodes
// direct computation? immediate evaluation...

nb::enum_<soil::edge_t>(module, "edge")
  .value("d4",  soil::edge_t::D4)
  .value("d8",  soil::edge_t::D8)
  .export_values();

// Magnitude of a precomputed 2-component gradient field, from any of
// grad_steepest/grad_quadratic/grad_centered below. This replaced the old
// flow-graph slope(height, flow, scale), which reported the slope only
// along the graph's chosen receiver and so carried its directional bias
// straight into the erosion law.
module.def("slope", [](const silt::tensor& gradient){
  return silt::tensor(soil::slope(gradient.as<float>()));
}, "gradient"_a);

// module.def("steepest", [](const silt::tensor& height){
//   return silt::tensor(soil::steepest(height.as<float>()));
// });

module.def("steepest", [](const silt::tensor& height, const soil::edge_t edge){
  return silt::tensor(soil::steepest(height.as<float>(), edge));
});

module.def("random_weighted", [](const silt::tensor& height, const soil::edge_t edge, silt::tensor rng){
  return silt::tensor(soil::random_weighted(height.as<float>(), edge, rng.as<silt::rng>()));
}, "height"_a, "edge"_a, "rng"_a);

// module.def("accumulate", [](const silt::tensor& graph, const silt::tensor& field){
//   return silt::tensor(soil::accumulate(graph.as<int>(), field.as<float>()));
// });

module.def("accumulate", [](const silt::tensor& graph, const silt::tensor& field, const soil::edge_t edge){
  return silt::tensor(soil::accumulate(graph.as<int>(), field.as<float>(), edge));
});

module.def("accumulate_decay", [](const silt::tensor& graph, const silt::tensor& field, const silt::tensor& decay, const soil::edge_t edge){
  return silt::tensor(soil::accumulate_decay(graph.as<int>(), field.as<float>(), decay.as<float>(), edge));
});

module.def("gaussian_blur", [](const silt::tensor& tensor, const float sigma){
    return silt::tensor(soil::gaussian_blur(tensor.as<float>(), sigma));
}, "tensor"_a, "sigma"_a);

module.def("gaussian_blur", [](const silt::tensor& tensor, const silt::tensor& sigma){
    return silt::tensor(soil::gaussian_blur(tensor.as<float>(), sigma.as<float>()));
}, "tensor"_a, "sigma"_a);

module.def("grad_steepest", [](const silt::tensor& tensor, const silt::vec3 scale){
    return silt::tensor(soil::grad_steepest(tensor.as<float>(), scale));
}, "tensor"_a, "scale"_a);

module.def("grad_quadratic", [](const silt::tensor& tensor, const silt::vec3 scale){
    return silt::tensor(soil::grad_quadratic(tensor.as<float>(), scale));
}, "tensor"_a, "scale"_a);

module.def("grad_centered", [](const silt::tensor& tensor, const silt::vec3 scale){
    return silt::tensor(soil::grad_centered(tensor.as<float>(), scale));
}, "tensor"_a, "scale"_a);

module.def("laplacian", [](const silt::tensor& tensor, const silt::vec2 scale){
    return silt::tensor(soil::laplacian(tensor.as<float>(), scale));
});

module.def("creep", [](const silt::tensor& height, const silt::vec3 scale, const float rate, const float critslope){
    return silt::tensor(soil::creep(height.as<float>(), scale, rate, critslope));
}, "height"_a, "scale"_a, "rate"_a, "critslope"_a = 0.0f);

module.def("creep_relax", [](const silt::tensor& height, const silt::vec3 scale, const float rate, const float critslope){
    return silt::tensor(soil::creep_relax(height.as<float>(), scale, rate, critslope));
}, "height"_a, "scale"_a, "rate"_a, "critslope"_a = 0.0f);

// Convenience: grad_centered + the normalize trick, in one call.
module.def("normal", [](const silt::tensor& tensor, const silt::vec3 scale){
    return silt::tensor(soil::normal(tensor.as<float>(), scale));
});

// The normalize trick alone, over a precomputed 2-component gradient
// field (see grad_steepest/grad_quadratic/grad_centered above).
module.def("normal", [](const silt::tensor& gradient){
    return silt::tensor(soil::normal(gradient.as<float>()));
}, "gradient"_a);

module.def("resize", [](const silt::tensor& tensor, const silt::shape shape_out){
    return silt::tensor(soil::resize(tensor.as<float>(), shape_out));
});

module.def("cone", [](const silt::shape shape, const silt::vec2 apex, const float height, const float dUdx, const float dUdy, const silt::vec2 scale){
    return silt::tensor(soil::cone(shape, apex, height, dUdx, dUdy, scale));
}, "shape"_a, "apex"_a, "height"_a, "dUdx"_a, "dUdy"_a, "scale"_a);

//
// Stream-Power Erosion
//

// In-place cores -- write into the passed `rate`/`height` tensor, no
// allocation. soillib.spl_rate/spl_apply (python/soillib/__init__.py) are
// the allocating out-of-place wrappers, torch-style (add_ vs add).

module.def("spl_rate_", [](silt::tensor rate, const silt::tensor& discharge, const silt::tensor& slope, const float K, const float m, const float n){
    soil::spl_rate(rate.as<float>(), discharge.as<float>(), slope.as<float>(), K, m, n);
}, "rate"_a, "discharge"_a, "slope"_a, "K"_a, "m"_a, "n"_a);

module.def("spl_apply_", [](silt::tensor height, const silt::tensor& rate, const float dt){
    soil::spl_apply(height.as<float>(), rate.as<float>(), dt);
}, "height"_a, "rate"_a, "dt"_a);

module.def("spl_relax_", [](silt::tensor relax, const silt::tensor& discharge, const silt::tensor& slope, const float K, const float m, const float n, const silt::vec3 scale){
    soil::spl_relax(relax.as<float>(), discharge.as<float>(), slope.as<float>(), K, m, n, scale);
}, "relax"_a, "discharge"_a, "slope"_a, "K"_a, "m"_a, "n"_a, "scale"_a);

module.def("spl_apply_exp_", [](silt::tensor height, const silt::tensor& rate, const silt::tensor& relax, const float dt){
    soil::spl_apply_exp(height.as<float>(), rate.as<float>(), relax.as<float>(), dt);
}, "height"_a, "rate"_a, "relax"_a, "dt"_a);

module.def("spill_limit", [](const silt::tensor& height, const silt::tensor& before, const float epsilon){
    return silt::tensor(soil::spill_limit(height.as<float>(), before.as<float>(), epsilon));
}, "height"_a, "before"_a, "epsilon"_a = 1e-6f);

module.def("spl_diffusivity_", [](silt::tensor diffusivity, const silt::tensor& discharge, const silt::tensor& slope, const float D0, const float k_D, const float m, const float n){
    soil::spl_diffusivity(diffusivity.as<float>(), discharge.as<float>(), slope.as<float>(), D0, k_D, m, n);
}, "diffusivity"_a, "discharge"_a, "slope"_a, "D0"_a, "k_D"_a, "m"_a, "n"_a);

module.def("spl_deposition_limit_", [](silt::tensor deposition, const silt::tensor& slope, const float fraction, const float length, const float floor, const float dt){
    soil::spl_deposition_limit(deposition.as<float>(), slope.as<float>(), fraction, length, floor, dt);
}, "deposition"_a, "slope"_a, "fraction"_a, "length"_a, "floor"_a, "dt"_a);

module.def("spl_decay_", [](silt::tensor decay, const silt::tensor& discharge, const float k_S, const float width, const float minimum){
    soil::spl_decay(decay.as<float>(), discharge.as<float>(), k_S, width, minimum);
}, "decay"_a, "discharge"_a, "k_S"_a, "width"_a, "minimum"_a);

module.def("spl_deposition_", [](silt::tensor deposition, const silt::tensor& Qs, const silt::tensor& Qw, const float k_S){
    soil::spl_deposition(deposition.as<float>(), Qs.as<float>(), Qw.as<float>(), k_S);
}, "deposition"_a, "Qs"_a, "Qw"_a, "k_S"_a);

//
// Path Integral Solution Functions
//

module.def("solve_uniform", [](
  const silt::tensor height,
  const silt::tensor source,
  const silt::tensor decay,
  silt::tensor rng,
  const silt::vec3 scale,
  const size_t count,
  const float drag
){

  return soil::solve_uniform (
    height.as<float>(),
    source.as<float>(),
    decay.as<float>(),
    rng.as<silt::rng>(),
    scale,
    count,
    drag
  );

}, "height"_a, "source"_a, "decay"_a, "rng"_a, "scale"_a, "count"_a, "drag"_a);

// module.def("suspend", [](
//   const silt::tensor flow,
//   const silt::vec2 scale,
//   const float ks
// ){
//   return soil::suspend(flow.as<float>(), scale, ks);
// });

module.def("transport_fluvial", [](
  silt::tensor layers,
  silt::tensor rainfall,
  silt::tensor discharge,
  silt::tensor discharge_track,
  silt::tensor mass,
  silt::tensor mass_track,
  silt::tensor momentum,
  silt::tensor momentum_track,
  silt::tensor albedo_bedrock,
  silt::tensor albedo_transport,
  silt::tensor albedo_surface,
  silt::tensor rng,
  const silt::vec3 scale,
  const soil::param_t param
) {
  soil::transport_fluvial (
    layers.as<float>(), 
    rainfall.as<float>(),
    discharge.as<float>(),
    discharge_track.as<float>(),
    mass.as<float>(),
    mass_track.as<float>(),
    momentum.as<float>(),
    momentum_track.as<float>(),
    albedo_bedrock.as<float>(),
    albedo_transport.as<float>(),
    albedo_surface.as<float>(),
    rng.as<silt::rng>(),
    scale, param
  );
});

module.def("transport_debris", [](
  silt::tensor layers,
  silt::tensor velocity,
  silt::tensor velocity_track,
  silt::tensor mass,
  silt::tensor mass_track,
  silt::tensor albedo_bedrock,
  silt::tensor albedo_transport,
  silt::tensor albedo_surface,
  silt::tensor rng,
  const silt::vec3 scale,
  const soil::param_t param
) {
  soil::transport_debris (
    layers.as<float>(), 
    velocity.as<float>(),
    velocity_track.as<float>(),
    mass.as<float>(),
    mass_track.as<float>(),
    albedo_bedrock.as<float>(),
    albedo_transport.as<float>(),
    albedo_surface.as<float>(),
    rng.as<silt::rng>(),
    scale, param
  );
});

module.def("mass_transfer", [](
  silt::tensor deltas,
  silt::tensor layers,
  silt::tensor uplift,
  silt::tensor discharge,
  silt::tensor mass,
  silt::tensor momentumFluvial,
  silt::tensor debris,
  silt::tensor momentumDebris,
  silt::tensor albedo_bedrock,
  silt::tensor albedo_transport_fluvial,
  silt::tensor albedo_transport_debris,
  silt::tensor albedo_surface,
  const silt::vec3 scale,
  const soil::param_t param
) {
  soil::mass_transfer (
    deltas.as<float>(), 
    layers.as<float>(), 
    uplift.as<float>(),
    discharge.as<float>(),
    mass.as<float>(),
    momentumFluvial.as<float>(),
    debris.as<float>(),
    momentumDebris.as<float>(),
    albedo_bedrock.as<float>(),
    albedo_transport_fluvial.as<float>(),
    albedo_transport_debris.as<float>(),
    albedo_surface.as<float>(),
    scale, param
  );
});

module.def("mass_creep", [](
  silt::tensor delta,
  silt::tensor layers,
  const silt::vec3 scale,
  const soil::param_t param
) {
  soil::mass_creep (
    delta.as<float>(),
    layers.as<float>(),
    scale, param
  );
});

module.def("layer_merge", [](
  silt::tensor height,
  silt::tensor layers
) {
  soil::layer_merge (
    height.as<float>(),
    layers.as<float>()
  );
});

module.def("albedo_layer", [](
  silt::tensor albedo,
  const silt::tensor albedoBedrock,
  const silt::tensor albedoSediment,
  const silt::tensor layers,
  const float scaleSediment,
  const silt::vec3 shiftSediment
) {
  soil::albedo_layer (
    albedo.as<float>(),
    albedoBedrock.as<float>(),
    albedoSediment.as<float>(),
    layers.as<float>(),
    scaleSediment,
    shiftSediment
  );
});

module.def("albedo_stratum", [](
  silt::tensor albedoBedrock,
  const silt::tensor uplift,
  const silt::tensor layers,
  const silt::vec3 scale,
  const soil::param_t param,
  const silt::vec3 colorA,
  const silt::vec3 colorB,
  const float age,
  const float freq
) {
  soil::albedo_stratum (
    albedoBedrock.as<float>(),
    uplift.as<float>(),
    layers.as<float>(),
    scale, param, 
    colorA, colorB,
    age, freq
  );
});


module.def("albedo_discharge", [](
  silt::tensor albedo,
  const silt::tensor discharge,
  const silt::vec3 colorDischarge,
  const float extinction,
  const float scale
) {
  soil::albedo_discharge (
    albedo.as<float>(),
    discharge.as<float>(),
    colorDischarge,
    extinction,
    scale
  );
});

//
// Noise Operations
//

auto noise_t = nb::class_<soil::noise_param_t>(module, "noise_t");
noise_t.def(nb::init<>());
noise_t.def_rw("seed", &soil::noise_param_t::seed);
noise_t.def_rw("gain", &soil::noise_param_t::gain);
noise_t.def_rw("lacunarity", &soil::noise_param_t::lacunarity);
noise_t.def_rw("octaves", &soil::noise_param_t::octaves);
noise_t.def_rw("frequency", &soil::noise_param_t::frequency);
noise_t.def_rw("ext", &soil::noise_param_t::ext);
module.def("noise", &soil::noise);

// A spectrum arrives as a plain sequence of per-octave amplitudes, coarsest
// first, so whatever composed it - a power law, a curve the user drew, a band
// pass - hands over the same thing. Longer than the spectrum holds is an
// error and not a truncation: silently dropping the fine octaves would show
// up as a field that just looks wrong.
module.def("noise_fractal", [](
  const silt::shape shape,
  const silt::vec2 period,
  const std::vector<float> spectrum,
  const float lacunarity,
  const float warp,
  const int seed
){
  if(spectrum.size() > (size_t)soil::spectrum_t::MAX)
    throw std::invalid_argument("spectrum holds more octaves than "
                                "soil::spectrum_t::MAX");

  soil::spectrum_t held;
  held.octaves = (int)spectrum.size();
  for(size_t k = 0; k < spectrum.size(); ++k)
    held.amplitude[k] = spectrum[k];

  return silt::tensor(soil::noise_fractal(shape, period, held,
                                          lacunarity, warp, seed));
}, "shape"_a, "period"_a, "spectrum"_a, "lacunarity"_a = 2.0f,
   "warp"_a = 0.0f, "seed"_a = 0);

// The power law as a list, so a caller that only wants a hurst exponent does
// not have to reimplement it to pass a spectrum.
module.def("spectrum_power", [](
  const int octaves,
  const float hurst,
  const float lacunarity
){
  const soil::spectrum_t spectrum = soil::spectrum_power(octaves, hurst, lacunarity);
  return std::vector<float>(spectrum.amplitude,
                            spectrum.amplitude + spectrum.octaves);
}, "octaves"_a, "hurst"_a = 1.0f, "lacunarity"_a = 2.0f);

/*
module.def("flow", [](const silt::tensor& tensor, const soil::index& index){
  return soil::flow(tensor, index);
});

module.def("direction", [](const silt::tensor& tensor, const soil::index& index){
  return soil::direction(tensor, index);
});

module.def("accumulation", [](const silt::tensor& tensor, const soil::index& index, int iterations, int samples){
  return soil::accumulation(tensor, index, iterations, samples);
});

module.def("accumulation_weighted", [](const silt::tensor& tensor, const silt::tensor& weights, const soil::index& index, int iterations, int samples, bool reservoir){
  return soil::accumulation(tensor, weights, index, iterations, samples, reservoir);
});

module.def("accumulation_exhaustive", [](const silt::tensor& tensor, const soil::index& index){
  return soil::accumulation_exhaustive(tensor, index);
});

module.def("accumulation_exhaustive_weighted", [](const silt::tensor& tensor, const soil::index& index, const silt::tensor& weights){
  return soil::accumulation_exhaustive(tensor, index, weights);
});

module.def("upstream", [](const silt::tensor& tensor, const soil::index& index, const glm::ivec2 target){
  return soil::upstream(tensor, index, target);
});

module.def("distance", [](const silt::tensor& tensor, const soil::index& index, const glm::ivec2 target){
  return soil::distance(tensor, index, target);
});
*/

//
// Point-Based Operations
//

/*
module.def("sampleN", [](const soil::index& index, const size_t N){
  return soil::sample_N(index, N);
});

module.def("sample_halton", [](const soil::index& index, const size_t N){
  return soil::sample_halton(index, N);
});

module.def("sample_lerp", [](const silt::tensor& field, const soil::index& index, const silt::tensor& pos){
  return soil::sample_lerp(field, index, pos);
});

module.def("sample_grad", [](const silt::tensor& field, const soil::index& index, const silt::tensor& pos){
  return soil::sample_grad(field, index, pos);
});

module.def("concat", [](const silt::tensor& a, const silt::tensor& b){
  return soil::concat(a, b);
});

module.def("select_index", [](const silt::tensor& source, const silt::tensor& index){
  return soil::select_index(source, index);
});
*/

}
