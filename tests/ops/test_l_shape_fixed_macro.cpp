#include <ecc_placeopt/macro_place_db.h>
#include <ecc_placeopt/ops/routability/l_shape_routability.h>

int main() {
  using namespace ecc_placeopt;
  torch::set_num_threads(2);
  MacroPlaceDB db;
  db.xh = db.yh = 40.;
  db.node_x = {-2., 6.};
  db.node_y = {5., 0.};
  db.node_size_x = {14., 8.};
  db.node_size_y = {10., 12.};
  db.fixed_macro_idx = {0, 1};

  ops::LShapeTargets targets;
  targets.supply_original_h = torch::full({4, 4}, 10.f);
  targets.supply_original_h.index_put_({0, 0}, 100.f);
  targets.supply_original_v = torch::full({4, 4}, 20.f);
  targets.fix_usage_map_h = torch::full({4, 4}, 2.f);
  targets.fix_usage_map_v = torch::full({4, 4}, 1.f);
  ops::LShapeElectricPotential potential(db, 4, 4, targets, true);

  const auto expected_source = torch::tensor({{0.5f, 0.5f, 0.f, 0.f}, {0.4f, 0.1f, 0.f, 0.f},
                                               {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}});
  TORCH_CHECK(torch::allclose(potential.macro_source_map, expected_source),
              "a clipped macro and an overlapping macro must contribute their largest per-bin coverage");
  TORCH_CHECK(std::abs(potential.fixed_tracks_h[0][0].item<float>() - 18.25) < 1e-5,
              "the high capacity bin must be capped at the positive-capacity 95th percentile");
  TORCH_CHECK(torch::allclose(potential.fixed_tracks_v, 1.f + expected_source * 20.f),
              "vertical macro usage must use the vertical track capacity");
  return 0;
}
