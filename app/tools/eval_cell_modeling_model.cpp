// Public piecewise owner, state tables, lookup cache and coordinate adjoints.
#include <ecc_placeopt/config/config_loader.h>
#include <ecc_placeopt/ops/cell_modeling/cell_modeling.h>
#include <torch/serialize.h>

#include <fstream>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: eval_cell_modeling_model <inputs.pt> <outputs.pt>\n"; return 2; }
  try {
    using namespace ecc_placeopt;
    std::ifstream stream(argv[1], std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
    auto input = torch::pickle_load(bytes).toGenericDict();
    auto get = [&](const std::string& key) { return input.at(key).toTensor(); };
    torch::set_num_threads(input.at("num_threads").toInt());
    Params params;
    const auto settings = Params::Json::parse(input.at("params").toStringRef());
    for (const auto& [key, value] : settings.items()) params.set(key, value);
    PlaceOptConfig cfg = parse_placeopt_config(params);
    ArcLutBank luts;
    luts.f_delay = LutTensors{get("data.f_delay.values"), get("data.f_delay.trans"), get("data.f_delay.cap"), get("data.f_delay.dims")};
    luts.r_delay = LutTensors{get("data.r_delay.values"), get("data.r_delay.trans"), get("data.r_delay.cap"), get("data.r_delay.dims")};
    luts.f_trans = LutTensors{get("data.f_trans.values"), get("data.f_trans.trans"), get("data.f_trans.cap"), get("data.f_trans.dims")};
    luts.r_trans = LutTensors{get("data.r_trans.values"), get("data.r_trans.trans"), get("data.r_trans.cap"), get("data.r_trans.dims")};
    ops::CellModeling model(get("data.cells"), get("data.arcs"), luts, cfg);
    c10::Dict<std::string, torch::Tensor> output;
    Params::Json metadata = Params::Json::object();
    auto put = [&](const std::string& key, const torch::Tensor& value) { output.insert(key, value.detach().clone()); };
    put("vt_order", model.vt_order_tensor);
    metadata["model"] = {{"num_libcell_main_ids", model.num_libcell_main_ids}, {"max_arc_offset", model.max_arc_offset}};
    const auto coeffs = model.regression_coeffs();
    for (size_t i = 0; i < ops::kPrimaryCellDatasetCount; ++i) {
      if (coeffs[i].defined()) put("coeff." + std::string(ops::cell_dataset_name(static_cast<ops::CellDatasetId>(i))), coeffs[i]);
    }
    for (size_t i = 0; i < model.piecewise_state.size(); ++i) {
      if (!model.piecewise_state[i].has_value()) continue;
      const auto& state = *model.piecewise_state[i];
      const std::string name(ops::cell_dataset_name(static_cast<ops::CellDatasetId>(i)));
      const auto p = "state." + name + ".";
      put(p + "size_table", state.size_table); put(p + "arc_index_table", state.arc_index_table);
      put(p + "size_count", state.size_count); put(p + "vt_available", state.vt_available);
      put(p + "_size_table_flat", state.size_table_flat); put(p + "_arc_index_table_flat", state.arc_index_table_flat);
      put(p + "_size_count_flat", state.size_count_flat); put(p + "_vt_available_flat", state.vt_available_flat);
      metadata[p] = {{"_num_arc_offsets", state.num_arc_offsets}, {"_num_vt_slots", state.num_vt_slots},
        {"size_view_alias", state.size_table.is_alias_of(state.size_table_flat)}, {"arc_view_alias", state.arc_index_table.is_alias_of(state.arc_index_table_flat)}};
    }
    std::set<std::string> queries;
    for (const auto& entry : input) {
      std::string key = entry.key().toStringRef();
      if (key.size() > 7 && key.substr(key.size()-7) == ".method") queries.insert(key.substr(0, key.size()-7));
    }
    for (const auto& tag : queries) {
      auto main = get(tag + ".main"), arc = get(tag + ".arc");
      auto vt = get(tag + ".vt").detach().requires_grad_(true), size = get(tag + ".size").detach().requires_grad_(true);
      auto slew = get(tag + ".slew").detach().requires_grad_(true), cap = get(tag + ".cap").detach().requires_grad_(true);
      auto loss = torch::zeros({}, slew.options());
      if (input.at(tag + ".method").toInt() == 0) {
        auto result = model.forward(main, arc, vt, size, slew, cap);
        const std::array<std::pair<const char*, torch::Tensor>, 4> outputs{
            {{"cell_fall", result.cell_fall}, {"cell_rise", result.cell_rise},
             {"fall_transition", result.fall_transition}, {"rise_transition", result.rise_transition}}};
        for (const auto& [name, value] : outputs) { put(tag + ".value." + name, value); loss = loss + (value * get(tag + ".grad_output")).sum(); }
      } else {
        auto value = model.forward(main, arc, vt, size, slew, cap, get(tag + ".types"));
        put(tag + ".value.selected", value); loss = loss + (value * get(tag + ".grad_output")).sum();
      }
      std::vector<bool> defined(4, false);
      if (loss.requires_grad()) {
        auto gradients = torch::autograd::grad({loss}, {vt, size, slew, cap}, {}, false, false, true);
        for (int i = 0; i < 4; ++i) {
          defined[i] = gradients[i].defined();
          if (defined[i]) put(tag + ".gradient." + std::to_string(i), gradients[i]);
        }
      }
      metadata[tag] = {{"defined_gradients", defined}, {"loss_requires_grad", loss.requires_grad()}};
    }
    for (size_t i = 0; i < model.piecewise_state.size(); ++i) {
      if (!model.piecewise_state[i].has_value()) continue;
      const auto id = static_cast<ops::CellDatasetId>(i);
      const auto& state = *model.piecewise_state[i];
      const std::string name(ops::cell_dataset_name(id));
      metadata["state." + name + "."]["_all_luts_2d_only"] = state.all_luts_2d_only ? Params::Json(*state.all_luts_2d_only) : Params::Json(nullptr);
      auto& cache = model.ensure_lut_runtime_lookup_cache(id);
      const auto p = "cache." + name + ".";
      put(p + "trans_dims", cache.trans_dims); put(p + "cap_dims", cache.cap_dims); put(p + "values_3d", cache.values_3d);
      put(p + "trans_tables", cache.trans_tables); put(p + "cap_tables", cache.cap_tables);
      if (cache.coeff_table.defined()) put(p + "coeff_table", cache.coeff_table);
    }
    if (settings.contains("cache_report") && settings.at("cache_report").is_boolean() && settings.at("cache_report").get<bool>()) {
      metadata["cache"] = model.cache_summary();
    }
    auto saved = torch::pickle_save(output);
    std::ofstream(argv[2], std::ios::binary).write(saved.data(), saved.size());
    std::ofstream(std::string(argv[2]) + ".json") << metadata.dump(2) << '\n';
  } catch (const std::exception& error) { std::cerr << "eval_cell_modeling_model: " << error.what() << '\n'; return 1; }
  return 0;
}
