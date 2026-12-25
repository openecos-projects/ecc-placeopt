// Native virtual_cell_density.py, with typed endpoint ids and an explicit
// ElectricPotential factory in place of prepared-input dictionaries.
#include <ecc_placeopt/ops/buffer_insertion/virtual_cell_density.h>

#include <cmath>
#include <algorithm>

namespace ecc_placeopt::ops {
namespace {
torch::Tensor validate_counts(const torch::Tensor& counts) {
  TORCH_CHECK(counts.defined() && counts.dim() == 1,
              "virtual-cell counts must be a flat tensor");
  auto value = counts.detach().cpu();
  TORCH_CHECK(torch::isfinite(value).all().item<bool>(), "virtual-cell counts must be finite");
  TORCH_CHECK(torch::equal(value, value.round()), "virtual-cell counts must be integer-valued");
  TORCH_CHECK(!(value < 0).any().item<bool>(), "virtual-cell counts must be nonnegative");
  return value.to(torch::kLong);
}
void validate_endpoints(const torch::Tensor& px, const torch::Tensor& py,
                        const torch::Tensor& cx, const torch::Tensor& cy) {
  for (const auto* value : {&px, &py, &cx, &cy}) {
    TORCH_CHECK(value->defined() && value->dim() == 1 && value->is_floating_point(), "virtual endpoints must be flat floating tensors");
    TORCH_CHECK(value->device() == px.device() && value->scalar_type() == px.scalar_type()
                && value->sizes() == px.sizes(), "virtual endpoints must share shape, device and dtype");
  }
}
}  // namespace

VirtualCellPositions build_equal_spaced_virtual_positions(
    const torch::Tensor& px, const torch::Tensor& py, const torch::Tensor& cx, const torch::Tensor& cy,
    const torch::Tensor& counts) {
  validate_endpoints(px, py, cx, cy);
  auto values = validate_counts(counts).to(px.device());
  TORCH_CHECK(values.numel() == px.numel(), "counts must have one entry per segment");
  auto active = (values > 0).nonzero().flatten();
  if (!active.numel()) {
    auto empty = px.slice(0, 0, 0);
    return {empty, py.slice(0, 0, 0), active, torch::empty({0}, active.options()), empty};
  }
  auto selected = values.index_select(0, active);
  auto rows = torch::repeat_interleave(active, selected, 0);
  auto starts = selected.cumsum(0) - selected;
  auto repeated_starts = torch::repeat_interleave(starts, selected, 0);
  auto repeaters = torch::arange(selected.sum().item<int64_t>(), active.options()) - repeated_starts + 1;
  auto fractions = repeaters.to(px.scalar_type()) / (values.index_select(0, rows).to(px.scalar_type()) + 1.0);
  auto x = px.index_select(0, rows) + (cx.index_select(0, rows) - px.index_select(0, rows)) * fractions;
  auto y = py.index_select(0, rows) + (cy.index_select(0, rows) - py.index_select(0, rows)) * fractions;
  return {x, y, rows, repeaters, fractions};
}

torch::Tensor build_combined_virtual_position(const torch::Tensor& pos, const torch::Tensor& vx,
    const torch::Tensor& vy, int64_t movable, int64_t fixed, int64_t filler) {
  TORCH_CHECK(pos.dim() == 1 && pos.is_floating_point() && pos.numel() % 2 == 0,
              "pos must contain concatenated floating x/y coordinates");
  const auto nodes = pos.numel() / 2;
  TORCH_CHECK(movable >= 0 && fixed >= 0 && filler >= 0 && movable + fixed + filler == nodes,
              "virtual density node counts do not match pos");
  TORCH_CHECK(vx.dim() == 1 && vx.sizes() == vy.sizes() && vx.scalar_type() == pos.scalar_type()
              && vy.scalar_type() == pos.scalar_type() && vx.device() == pos.device() && vy.device() == pos.device(),
              "virtual positions must match the physical position domain");
  auto x = pos.slice(0, 0, nodes), y = pos.slice(0, nodes);
  auto combined_x = torch::cat({x.slice(0, 0, movable), vx, x.slice(0, movable, movable + fixed), x.slice(0, movable + fixed)});
  auto combined_y = torch::cat({y.slice(0, 0, movable), vy, y.slice(0, movable, movable + fixed), y.slice(0, movable + fixed)});
  return torch::cat({combined_x, combined_y});
}

VirtualCellDensity::VirtualCellDensity(torch::Tensor counts, torch::Tensor parent_ids, torch::Tensor child_ids,
    torch::Tensor sx, torch::Tensor sy, torch::Tensor macro_mask, int64_t movable, int64_t fixed, int64_t filler,
    double width, double height, Factory factory)
    : counts_(std::move(counts)), parent_ids_(parent_ids.to(torch::kCPU, torch::kLong)),
      child_ids_(child_ids.to(torch::kCPU, torch::kLong)), size_x_(std::move(sx)), size_y_(std::move(sy)),
      macro_mask_(std::move(macro_mask)), num_movable_(movable), num_fixed_(fixed), num_filler_(filler),
      buffer_width_(width), buffer_height_(height), factory_(std::move(factory)) {
  TORCH_CHECK(parent_ids_.dim() == 1 && parent_ids_.sizes() == child_ids_.sizes()
              && parent_ids_.numel() == counts_.numel(), "virtual density requires one endpoint pair per segment");
  TORCH_CHECK(size_x_.dim() == 1 && size_x_.sizes() == size_y_.sizes()
              && size_x_.numel() == movable + fixed + filler, "virtual density requires the complete physical/filler sizes");
  TORCH_CHECK(std::isfinite(width) && std::isfinite(height) && width > 0 && height > 0,
              "virtual buffer dimensions must be finite and positive");
  TORCH_CHECK(factory_, "virtual density requires an ElectricPotential factory");
}

void VirtualCellDensity::prepare_layout(const torch::Tensor& pos) {
  if (layout_version_ == counts_._version() && layout_dtype_ == pos.scalar_type()
      && layout_device_ && *layout_device_ == pos.device()) return;
  auto counts = validate_counts(counts_);
  auto active = (counts > 0).nonzero().flatten();
  auto selected = counts.index_select(0, active);
  auto dummy = torch::zeros({active.numel()}, pos.options().requires_grad(false));
  auto layout = build_equal_spaced_virtual_positions(dummy, dummy, dummy, dummy, selected);
  auto rows = active.to(pos.device()).index_select(0, layout.segment_indices);
  parent_ = parent_ids_.to(pos.device()).index_select(0, rows); child_ = child_ids_.to(pos.device()).index_select(0, rows);
  fractions_ = layout.fractions;
  auto values = selected.contiguous();
  active_counts_.clear();
  if (values.numel()) active_counts_.assign(values.const_data_ptr<int64_t>(), values.const_data_ptr<int64_t>() + values.numel());
  auto ids = active.contiguous();
  std::vector<int64_t> active_rows;
  if (ids.numel()) active_rows.assign(ids.const_data_ptr<int64_t>(), ids.const_data_ptr<int64_t>() + ids.numel());
  metadata = {{"active_virtual_cell_count", rows.numel()}, {"active_segment_count", active.numel()},
              {"active_segment_rows", active_rows},
              {"density_to_z_gradient", false}};
  layout_version_ = counts_._version(); layout_dtype_ = pos.scalar_type(); layout_device_ = pos.device();
}

bool VirtualCellDensity::active(const torch::Tensor& pos) {
  prepare_layout(pos);
  return parent_.numel() != 0;
}

double VirtualCellDensity::area(const torch::Tensor& pos) {
  prepare_layout(pos);
  return parent_.numel() * buffer_width_ * buffer_height_;
}

std::shared_ptr<ElectricPotential> VirtualCellDensity::density_op(const torch::Tensor& pos) {
  const auto key = std::make_tuple(active_counts_, pos.scalar_type(), pos.device().str());
  auto found = density_ops_.find(key);
  if (found != density_ops_.end()) return found->second;
  const auto count = parent_.numel();
  auto options = pos.options().requires_grad(false);
  auto sx = size_x_.to(options), sy = size_y_.to(options);
  VirtualDensityLayout layout;
  layout.size_x = torch::cat({sx.slice(0, 0, num_movable_), torch::full({count}, buffer_width_, options), sx.slice(0, num_movable_)});
  layout.size_y = torch::cat({sy.slice(0, 0, num_movable_), torch::full({count}, buffer_height_, options), sy.slice(0, num_movable_)});
  layout.num_movable = num_movable_ + count;
  layout.sorted_node_map = torch::argsort(layout.size_x.slice(0, 0, layout.num_movable)).to(torch::kInt32);
  if (macro_mask_.defined()) {
    layout.movable_macro_mask = torch::cat({macro_mask_.to(pos.device(), torch::kBool).slice(0, 0, num_movable_),
                                          torch::zeros({count}, pos.options().dtype(torch::kBool).requires_grad(false))});
  }
  auto op = factory_(layout);
  density_ops_.emplace(key, op);
  return op;
}

torch::Tensor VirtualCellDensity::combined_position(const torch::Tensor& pos, const torch::Tensor& x, const torch::Tensor& y) {
  prepare_layout(pos);
  TORCH_CHECK(parent_.numel(), "empty virtual density must use the physical density operator");
  auto px = x.to(pos.device(), pos.scalar_type()), py = y.to(pos.device(), pos.scalar_type());
  TORCH_CHECK(px.dim() == 1 && px.sizes() == py.sizes()
              && std::min(parent_.min().item<int64_t>(), child_.min().item<int64_t>()) >= 0
              && std::max(parent_.max().item<int64_t>(), child_.max().item<int64_t>()) < px.numel(),
              "virtual endpoints lie outside the live Steiner coordinate domain");
  auto vx = (1 - fractions_) * px.index_select(0, parent_);
  vx = vx + fractions_ * px.index_select(0, child_);
  vx = vx - buffer_width_ * .5;
  auto vy = (1 - fractions_) * py.index_select(0, parent_);
  vy = vy + fractions_ * py.index_select(0, child_);
  vy = vy - buffer_height_ * .5;
  return build_combined_virtual_position(pos, vx, vy, num_movable_, num_fixed_, num_filler_);
}

torch::Tensor VirtualCellDensity::forward(const torch::Tensor& pos, const torch::Tensor& x, const torch::Tensor& y) {
  auto combined = combined_position(pos, x, y);
  return density_op(pos)->forward(combined);
}

std::pair<torch::Tensor, torch::Tensor> VirtualCellDensity::overflow(
    const torch::Tensor& pos, const torch::Tensor& x, const torch::Tensor& y) {
  auto combined = combined_position(pos, x, y);
  auto result = density_op(pos)->overflow(combined);
  return {result.first.reshape({1}), result.second.reshape({1})};
}

void VirtualCellDensity::reset() { density_ops_.clear(); }
}  // namespace ecc_placeopt::ops
