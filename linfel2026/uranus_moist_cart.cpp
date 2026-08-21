// C/C++
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

// yaml
#include <yaml-cpp/yaml.h>

// kintera
#include <kintera/constants.h>

#include <kintera/kinetics/evolve_implicit.hpp>
#include <kintera/kinetics/kinetics.hpp>
#include <kintera/thermo/thermo.hpp>

// snap
#include <snap/input/command_line.hpp>
#include <snap/mesh/mesh.hpp>

using namespace snap;

namespace {

constexpr double kInitAlphaT = 0.5;
constexpr double kInitAlphaP = 0.5;
constexpr double kMaxExtrapDz = 1000.;
constexpr double kRefXCH4Guess = 0.;

std::string input_filename_or_default(CommandLine const* cli) {
  if (cli != nullptr && cli->input_filename != nullptr) {
    return cli->input_filename;
  }
  return "ura_CH4_H2S_baseline.yaml";
}

int species_offset(std::vector<std::string> const& species,
                   std::string const& name) {
  auto it = std::find(species.begin() + 1, species.end(), name);
  if (it == species.end()) return -1;
  return static_cast<int>(it - species.begin()) - 1;
}

int species_index(std::vector<std::string> const& species,
                  std::string const& name) {
  auto it = std::find(species.begin(), species.end(), name);
  if (it == species.end()) return -1;
  return static_cast<int>(it - species.begin());
}

torch::Tensor scalar_tensor(double value, torch::TensorOptions const& opts) {
  return torch::full({1}, value, opts);
}

void renormalize_xfrac(torch::Tensor& xfrac) {
  auto dry = 1. - xfrac.narrow(-1, 1, xfrac.size(-1) - 1).sum(-1);
  TORCH_CHECK(dry.item<double>() >= 0.,
              "[uranus_moist_cart] invalid mole fractions in problem block");
  xfrac.select(-1, 0).copy_(dry);
}

void sanitize_xfrac(torch::Tensor& xfrac, kintera::ThermoX& thermo_x) {
  auto gas_floor = thermo_x->options->gas_floor();
  int ngas = thermo_x->options->vapor_ids().size();
  int ncloud = thermo_x->options->cloud_ids().size();

  xfrac.narrow(-1, 0, ngas).clamp_min_(gas_floor);
  if (ncloud > 0) {
    xfrac.narrow(-1, ngas, ncloud).clamp_min_(0.);
  }
  xfrac /= xfrac.sum(-1, true);
}

void rainout_clouds(torch::Tensor& xfrac, kintera::ThermoX& thermo_x) {
  int ncloud = thermo_x->options->cloud_ids().size();
  if (ncloud <= 0) return;
  xfrac.narrow(-1, thermo_x->options->vapor_ids().size(), ncloud).zero_();
  sanitize_xfrac(xfrac, thermo_x);
}

torch::Tensor make_xfrac_template(YAML::Node const& config,
                                  std::vector<std::string> const& species,
                                  torch::TensorOptions const& opts,
                                  double xch4) {
  auto xfrac = torch::zeros({1, static_cast<int64_t>(species.size())}, opts);
  int ny = static_cast<int>(species.size()) - 1;
  int iCH4 = species_index(species, "CH4");

  for (int n = 1; n <= ny; ++n) {
    auto xmixr = config["problem"]["x" + species[n]].as<double>(0.);
    xfrac.index_put_({0, n}, xmixr);
  }
  if (iCH4 >= 0) {
    xfrac.index_put_({0, iCH4}, xch4);
  }
  renormalize_xfrac(xfrac);
  return xfrac;
}

void equilibrate_tp(kintera::ThermoX& thermo_x, torch::Tensor& temp,
                    torch::Tensor& pres, torch::Tensor& xfrac, bool rainout) {
  sanitize_xfrac(xfrac, thermo_x);
  thermo_x->forward(temp, pres, xfrac);
  sanitize_xfrac(xfrac, thermo_x);
  if (rainout) {
    rainout_clouds(xfrac, thermo_x);
  }
}

void extrapolate_moist(kintera::ThermoX& thermo_x, torch::Tensor& temp,
                       torch::Tensor& pres, torch::Tensor& xfrac, double dz,
                       double grav, bool rainout) {
  sanitize_xfrac(xfrac, thermo_x);
  thermo_x->extrapolate_dz(
      temp, pres, xfrac,
      kintera::ExtrapOptions().dz(dz).grav(grav).ds_dz(0.).rainout(rainout));
  sanitize_xfrac(xfrac, thermo_x);
}

void extrapolate_isothermal(torch::Tensor& temp, torch::Tensor& pres,
                            torch::Tensor& xfrac, double dz, double grav,
                            bool rainout, kintera::ThermoX& thermo_x) {
  auto temp0 = temp.item<double>();
  auto pres0 = pres.item<double>();
  equilibrate_tp(thermo_x, temp, pres, xfrac, rainout);
  auto mmw0 = (thermo_x->mu * xfrac).sum(-1).item<double>();
  auto pres_new = pres0 * std::exp(-grav * mmw0 * dz /
                                   (kintera::constants::Rgas * temp0));

  for (int iter = 0; iter < thermo_x->options->max_iter(); ++iter) {
    pres.fill_(pres_new);
    temp.fill_(temp0);
    equilibrate_tp(thermo_x, temp, pres, xfrac, rainout);
    auto mmw1 = (thermo_x->mu * xfrac).sum(-1).item<double>();
    auto pres_next = pres0 * std::exp(-0.5 * (mmw0 + mmw1) * grav * dz /
                                      (kintera::constants::Rgas * temp0));
    if (std::abs(std::log(pres_next / pres_new)) <
        10. * thermo_x->options->ftol()) {
      pres_new = pres_next;
      break;
    }
    pres_new = pres_next;
  }

  pres.fill_(pres_new);
  temp.fill_(temp0);
  equilibrate_tp(thermo_x, temp, pres, xfrac, rainout);
}

void apply_vertical_substep(torch::Tensor& temp, torch::Tensor& pres,
                            torch::Tensor& xfrac, double dz, double grav,
                            double Tmin, bool rainout,
                            kintera::ThermoX& thermo_x) {
  if (std::abs(dz) == 0.) return;

  if (dz <= 0.) {
    extrapolate_moist(thermo_x, temp, pres, xfrac, dz, grav, rainout);
    return;
  }

  if (temp.item<double>() <= Tmin) {
    temp.fill_(Tmin);
    extrapolate_isothermal(temp, pres, xfrac, dz, grav, rainout, thermo_x);
    temp.fill_(Tmin);
    return;
  }

  auto temp_trial = temp.clone();
  auto pres_trial = pres.clone();
  auto xfrac_trial = xfrac.clone();
  extrapolate_moist(thermo_x, temp_trial, pres_trial, xfrac_trial, dz, grav,
                    rainout);

  if (temp_trial.item<double>() >= Tmin) {
    temp.copy_(temp_trial);
    pres.copy_(pres_trial);
    xfrac.copy_(xfrac_trial);
    return;
  }

  double lo = 0.;
  double hi = dz;
  for (int iter = 0; iter < 40; ++iter) {
    auto mid = 0.5 * (lo + hi);
    auto temp_mid = temp.clone();
    auto pres_mid = pres.clone();
    auto xfrac_mid = xfrac.clone();
    extrapolate_moist(thermo_x, temp_mid, pres_mid, xfrac_mid, mid, grav,
                      rainout);
    if (temp_mid.item<double>() > Tmin) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  extrapolate_moist(thermo_x, temp, pres, xfrac, hi, grav, rainout);
  temp.fill_(Tmin);

  if (dz > hi) {
    extrapolate_isothermal(temp, pres, xfrac, dz - hi, grav, rainout, thermo_x);
    temp.fill_(Tmin);
  }
}

void apply_vertical_step(torch::Tensor& temp, torch::Tensor& pres,
                         torch::Tensor& xfrac, double dz, double grav,
                         double Tmin, bool rainout,
                         kintera::ThermoX& thermo_x) {
  if (std::abs(dz) <= kMaxExtrapDz) {
    apply_vertical_substep(temp, pres, xfrac, dz, grav, Tmin, rainout,
                           thermo_x);
    return;
  }

  int nstep = static_cast<int>(std::ceil(std::abs(dz) / kMaxExtrapDz));
  double dz_step = dz / nstep;
  for (int n = 0; n < nstep; ++n) {
    apply_vertical_substep(temp, pres, xfrac, dz_step, grav, Tmin, rainout,
                           thermo_x);
  }
}

double level_spacing(MeshBlock block, int i0, int i1) {
  auto x1v = block->pcoord->x1v;
  return x1v[i1].item<double>() - x1v[i0].item<double>();
}

int nearest_level(MeshBlock block, double z) {
  auto x1v = block->pcoord->x1v;
  int il = block->pcoord->il();
  int iu = block->pcoord->iu();
  int iref = il;
  auto best = std::abs(x1v[il].item<double>() - z);

  for (int i = il + 1; i <= iu; ++i) {
    auto dist = std::abs(x1v[i].item<double>() - z);
    if (dist < best) {
      best = dist;
      iref = i;
    }
  }
  return iref;
}

void store_level_state(int i, torch::Tensor const& temp,
                       torch::Tensor const& pres,
                       torch::Tensor const& xfrac,
                       std::vector<double>& temp_prof,
                       std::vector<double>& pres_prof,
                       std::vector<torch::Tensor>& xfrac_prof) {
  temp_prof[i] = temp.item<double>();
  pres_prof[i] = pres.item<double>();
  xfrac_prof[i] = xfrac.clone();
}

void build_column_profile(MeshBlock block, kintera::ThermoX& thermo_x,
                          torch::TensorOptions const& opts, double grav,
                          double Tmin, double temp_bot, double pres_bot,
                          torch::Tensor const& xfrac_bot, bool rainout,
                          std::vector<double>& temp_prof,
                          std::vector<double>& pres_prof,
                          std::vector<torch::Tensor>& xfrac_prof) {
  auto pcoord = block->pcoord;
  int il = pcoord->il();
  int iu = pcoord->iu();

  auto temp = scalar_tensor(temp_bot, opts);
  auto pres = scalar_tensor(pres_bot, opts);
  auto xfrac = xfrac_bot.clone();

  store_level_state(il, temp, pres, xfrac, temp_prof, pres_prof, xfrac_prof);
  for (int i = il + 1; i <= iu; ++i) {
    auto dz = level_spacing(block, i - 1, i);
    apply_vertical_step(temp, pres, xfrac, dz, grav, Tmin, rainout, thermo_x);
    store_level_state(i, temp, pres, xfrac, temp_prof, pres_prof, xfrac_prof);
  }
}

std::pair<double, double> evaluate_profile_at_z(
    MeshBlock block, kintera::ThermoX& thermo_x,
    torch::TensorOptions const& opts, std::vector<double> const& temp_prof,
    std::vector<double> const& pres_prof,
    std::vector<torch::Tensor> const& xfrac_prof,
    double z, double grav, double Tmin, bool rainout) {
  auto iref = nearest_level(block, z);

  auto temp = scalar_tensor(temp_prof[iref], opts);
  auto pres = scalar_tensor(pres_prof[iref], opts);
  auto xfrac = xfrac_prof[iref].clone();
  auto dz = z - block->pcoord->x1v[iref].item<double>();
  apply_vertical_step(temp, pres, xfrac, dz, grav, Tmin, rainout, thermo_x);
  return {temp.item<double>(), pres.item<double>()};
}

torch::Tensor mask_indices(torch::Tensor const& mask) {
  return torch::nonzero(mask).squeeze(-1);
}

void apply_batched_isothermal(torch::Tensor& temp, torch::Tensor& pres,
                              torch::Tensor& xfrac, double dz, double grav,
                              bool rainout,
                              kintera::ThermoX& thermo_x) {
  auto temp0 = temp.clone();
  auto pres0 = pres.clone();
  equilibrate_tp(thermo_x, temp, pres, xfrac, rainout);
  auto mmw0 = (thermo_x->mu * xfrac).sum(-1);
  auto pres_new = pres0 * torch::exp(-grav * mmw0 * dz /
                                     (kintera::constants::Rgas * temp0));

  for (int iter = 0; iter < thermo_x->options->max_iter(); ++iter) {
    pres.copy_(pres_new);
    temp.copy_(temp0);
    equilibrate_tp(thermo_x, temp, pres, xfrac, rainout);
    auto mmw1 = (thermo_x->mu * xfrac).sum(-1);
    auto pres_next = pres0 * torch::exp(-0.5 * (mmw0 + mmw1) * grav * dz /
                                        (kintera::constants::Rgas * temp0));
    if ((pres_next.log() - pres_new.log()).abs().max().item<double>() <
        10. * thermo_x->options->ftol()) {
      pres_new = pres_next;
      break;
    }
    pres_new = pres_next;
  }

  pres.copy_(pres_new);
  temp.copy_(temp0);
  equilibrate_tp(thermo_x, temp, pres, xfrac, rainout);
}

void apply_vertical_step_batched(torch::Tensor& temp, torch::Tensor& pres,
                                 torch::Tensor& xfrac, double dz, double grav,
                                 double Tmin, bool rainout,
                                 kintera::ThermoX& thermo_x) {
  int nstep = std::max(1, static_cast<int>(std::ceil(std::abs(dz) / kMaxExtrapDz)));
  double dz_step = dz / nstep;

  for (int n = 0; n < nstep; ++n) {
    auto mask_iso = temp <= Tmin;
    auto iso_idx = mask_indices(mask_iso);
    if (iso_idx.numel() > 0) {
      auto temp_iso = temp.index_select(0, iso_idx);
      auto pres_iso = pres.index_select(0, iso_idx);
      auto xfrac_iso = xfrac.index_select(0, iso_idx);
      temp_iso.fill_(Tmin);
      apply_batched_isothermal(temp_iso, pres_iso, xfrac_iso, dz_step, grav,
                               rainout,
                               thermo_x);
      temp_iso.fill_(Tmin);
      temp.index_copy_(0, iso_idx, temp_iso);
      pres.index_copy_(0, iso_idx, pres_iso);
      xfrac.index_copy_(0, iso_idx, xfrac_iso);
    }

    auto mask_moist = temp > Tmin;
    auto moist_idx = mask_indices(mask_moist);
    if (moist_idx.numel() > 0) {
      auto temp_m = temp.index_select(0, moist_idx);
      auto pres_m = pres.index_select(0, moist_idx);
      auto xfrac_m = xfrac.index_select(0, moist_idx);
      extrapolate_moist(thermo_x, temp_m, pres_m, xfrac_m, dz_step, grav,
                        rainout);
      temp_m.clamp_min_(Tmin);
      temp.index_copy_(0, moist_idx, temp_m);
      pres.index_copy_(0, moist_idx, pres_m);
      xfrac.index_copy_(0, moist_idx, xfrac_m);
    }
  }
}

void set_user_output_callback(MeshBlock block,
                              std::vector<std::string> const& species) {
  int iCH4 = species_offset(species, "CH4");
  int iCH4lp = species_offset(species, "CH4(l,p)");
  auto peos = block->phydro->peos;

  block->user_output_callback = [=](Variables const& vars) {
    auto const& w = vars.at("hydro_w");
    auto zeros = torch::zeros_like(w[IDN]);

    auto ch4_v = iCH4 >= 0 ? w[ICY + iCH4] : zeros;
    auto ch4_p = iCH4lp >= 0 ? w[ICY + iCH4lp] : zeros;

    Variables out;
    out["temp"] = peos->compute("W->T", {w});
    out["q_vapor"] = ch4_v;
    out["q_precip"] = ch4_p;
    out["q_CH4"] = ch4_v + ch4_p;
    return out;
  };
}

void initialize_block(MeshBlock block, Variables& vars,
                      YAML::Node const& config, torch::Device const& device) {
  auto T0 = config["problem"]["T0"].as<double>();
  auto P0 = config["problem"]["P0"].as<double>();
  auto z0 = config["problem"]["z0"].as<double>();
  auto Tmin = config["problem"]["Tmin"].as<double>();
  auto perturb = config["problem"]["perturb"].as<double>();
  auto random_seed = config["problem"]["random_seed"].as<int64_t>(1234);
  auto xCH4 = config["problem"]["xCH4"].as<double>();
  auto init_rainout = config["problem"]["init_rainout"].as<bool>(false);
  auto init_T_tol = config["problem"]["init_T_tol"].as<double>();
  auto init_logP_tol = config["problem"]["init_logP_tol"].as<double>();
  auto max_init_iter = config["problem"]["max_init_iter"].as<int>(100);
  auto grav = -config["forcing"]["const-gravity"]["grav1"].as<double>();

  auto pcoord = block->pcoord;
  auto peos = block->phydro->peos;
  auto modules = block->named_modules();
  auto thermo_y = std::dynamic_pointer_cast<kintera::ThermoYImpl>(
      modules["hydro.eos.thermo"]);
  TORCH_CHECK(thermo_y,
              "[uranus_moist_cart] hydro.eos.thermo is required for moist EOS");

  kintera::ThermoX thermo_x(thermo_y->options);
  thermo_x->to(device);

  auto const& species = thermo_y->options->species();
  int ny = static_cast<int>(species.size()) - 1;
  int nvar = peos->nvar();
  int nc1 = pcoord->options->nc1();
  int nc2 = pcoord->options->nc2();
  int nc3 = pcoord->options->nc3();
  int il = pcoord->il();
  int iu = pcoord->iu();

  auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(device);
  auto w = torch::zeros({nvar, nc3, nc2, nc1}, opts);
  std::vector<double> temp_bg(nc1), pres_bg(nc1);
  std::vector<torch::Tensor> xfrac_bg(nc1);

  auto xfrac_ref = make_xfrac_template(config, species, opts, kRefXCH4Guess);
  auto temp_guess = scalar_tensor(T0, opts);
  auto pres_guess = scalar_tensor(P0, opts);
  auto dz_ref_to_bot = pcoord->x1v[il].item<double>() - z0;
  apply_vertical_step(temp_guess, pres_guess, xfrac_ref, dz_ref_to_bot, grav,
                      Tmin, init_rainout, thermo_x);

  double temp_bot = temp_guess.item<double>();
  double pres_bot = pres_guess.item<double>();
  auto xfrac_bot = make_xfrac_template(config, species, opts, xCH4);

  int init_iter = 0;
  double temp_err = 0.;
  double logp_err = 0.;
  for (; init_iter < max_init_iter; ++init_iter) {
    build_column_profile(block, thermo_x, opts, grav, Tmin, temp_bot, pres_bot,
                         xfrac_bot, init_rainout, temp_bg, pres_bg, xfrac_bg);

    auto [temp_z0, pres_z0] =
        evaluate_profile_at_z(block, thermo_x, opts, temp_bg, pres_bg,
                              xfrac_bg, z0, grav, Tmin, init_rainout);
    temp_err = temp_z0 - T0;
    logp_err = std::log(pres_z0 / P0);

    std::cout << init_iter << "  " << temp_err << "  " << logp_err << std::endl;
    if (std::abs(temp_err) <= init_T_tol &&
        std::abs(logp_err) <= init_logP_tol) {
      break;
    }

    temp_bot -= kInitAlphaT * temp_err;
    pres_bot *= std::exp(-kInitAlphaP * logp_err);
  }

  TORCH_CHECK(init_iter < max_init_iter,
              "[uranus_moist_cart] initialization failed after ",
              max_init_iter, " iterations. dT(z0) = ", temp_err,
              " K, log(P(z0)/P0) = ", logp_err, ", bottom T = ", temp_bot,
              " K, bottom P = ", pres_bot, " Pa");

  int64_t ncol = static_cast<int64_t>(nc3) * nc2;
  torch::manual_seed(random_seed + block->options->layout()->rank());
  auto eps = perturb * torch::randn({ncol}, opts);

  auto temp = temp_bg[il] * (1. + eps);
  auto pres = pres_bg[il] * (1. + eps);
  auto xfrac = xfrac_bot.expand({ncol, xfrac_bot.size(-1)}).clone();

  for (int i = il; i <= iu; ++i) {
    auto conc = thermo_x->compute("TPX->V", {temp, pres, xfrac});
    auto dens = thermo_x->compute("V->D", {conc});
    auto yfrac = thermo_x->compute("X->Y", {xfrac});

    w[IPR].select(2, i).copy_(pres.view({nc3, nc2}));
    w[IDN].select(2, i).copy_(dens.view({nc3, nc2}));
    w.narrow(0, ICY, ny).select(3, i).copy_(yfrac.view({ny, nc3, nc2}));

    if (i < iu) {
      auto dz = level_spacing(block, i, i + 1);
      apply_vertical_step_batched(temp, pres, xfrac, dz, grav, Tmin,
                                  init_rainout, thermo_x);
    }
  }

  vars["hydro_w"] = w;
}

}  // namespace

int main(int argc, char** argv) {
  torch::set_num_threads(1);
  torch::set_num_interop_threads(1);

  auto cli = CommandLine::ParseArguments(argc, argv);
  if (!cli) return 0;

  auto infile = input_filename_or_default(cli);
  auto config = YAML::LoadFile(infile);

  auto mesh = Mesh(MeshOptionsImpl::from_yaml(infile));
  auto device = torch::Device(mesh->options->device_str());
  if (device.is_cuda()) {
    std::cout << "Running on CUDA" << std::endl;
  }
  mesh->to(device);

  auto modules = mesh->blocks.front()->named_modules();
  auto thermo_y = std::dynamic_pointer_cast<kintera::ThermoYImpl>(
      modules["hydro.eos.thermo"]);
  TORCH_CHECK(thermo_y,
              "[uranus_moist_cart] hydro.eos.thermo is required for moist EOS");

  for (auto const& block : mesh->blocks) {
    set_user_output_callback(block, thermo_y->options->species());
  }

  MeshVariables vars(mesh->blocks.size());
  if (cli->restart_filename == nullptr) {
    for (size_t i = 0; i < mesh->blocks.size(); ++i) {
      initialize_block(mesh->blocks[i], vars[i], config, device);
    }
  }

  double current_time = cli->restart_filename == nullptr
                            ? mesh->initialize(vars)
                            : mesh->initialize(vars, cli->restart_filename);
  mesh->make_outputs(vars, current_time);

  auto op_kinet = kintera::KineticsOptionsImpl::from_yaml(infile);
  auto kinet = kintera::Kinetics(op_kinet);
  kinet->to(device);

  kintera::ThermoX thermo_x(thermo_y->options);
  thermo_x->to(device);
  int ny = static_cast<int>(thermo_y->options->species().size()) - 1;

  int cycle = mesh->blocks.front()->cycle;
  while (!mesh->blocks.front()->pintg->stop(cycle, current_time)) {
    ++cycle;
    mesh->set_cycle(cycle);

    auto dt = mesh->max_time_step(vars);
    mesh->print_cycle_info(vars, current_time, dt);

    for (int stage = 0; stage < mesh->blocks.front()->pintg->stages.size();
         ++stage) {
      mesh->forward(vars, dt, stage);
    }

    for (size_t i = 0; i < vars.size(); ++i) {
      auto& block_vars = vars[i];
      auto peos = mesh->blocks[i]->phydro->peos;
      auto& hydro_u = block_vars["hydro_u"];
      auto& hydro_w = block_vars["hydro_w"];

      auto temp = peos->compute("W->T", {hydro_w});
      auto pres = hydro_w[IPR];
      auto xfrac = thermo_y->compute("Y->X", {hydro_w.narrow(0, ICY, ny)});
      auto conc = thermo_x->compute("TPX->V", {temp, pres, xfrac});
      auto cp_vol = thermo_x->compute("TV->cp", {temp, conc});
      auto conc_kinet = conc.slice(-1, 1, conc.size(-1));
      auto [rate, rc_ddC, rc_ddT] = kinet->forward(temp, pres, conc_kinet);
      auto jac =
          kinet->jacobian(temp, conc_kinet, cp_vol, rate, rc_ddC, rc_ddT);
      auto del_conc = kintera::evolve_implicit(rate, kinet->stoich, jac, dt);
      std::vector<int64_t> view_shape(del_conc.dim(), 1);
      view_shape[del_conc.dim() - 1] = -1;
      auto del_rho =
          del_conc / thermo_y->inv_mu.narrow(0, 1, ny).view(view_shape);
      hydro_u.narrow(0, ICY, ny) += del_rho.permute({3, 0, 1, 2});
    }

    int redo = mesh->check_redo(vars);
    if (redo > 0) {
      cycle = mesh->blocks.front()->cycle;
      continue;
    }
    if (redo < 0) break;

    current_time += dt;
    mesh->make_outputs(vars, current_time);
  }

  mesh->finalize(vars, current_time);
  CommandLine::Destroy();
  return 0;
}
