#pragma once

// Minimal Apache-2.0 linear assignment (Kuhn-Munkres / Hungarian) header
// providing the Matrix<T> and Munkres<T> interface expected by
// src/dreamplace/ops/independent_set_matching/src/hungarian_cpu.h.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

template <typename Data>
class Matrix {
 public:
  Matrix() = default;
  Matrix(std::size_t rows, std::size_t cols)
      : rows_(rows), columns_(cols), data_(rows * cols, Data{}) {}

  std::size_t rows() const { return rows_; }
  std::size_t columns() const { return columns_; }
  std::size_t minsize() const { return std::min(rows_, columns_); }

  void resize(std::size_t rows, std::size_t cols, Data fill = Data{}) {
    std::vector<Data> next(rows * cols, fill);
    const std::size_t copy_rows = std::min(rows_, rows);
    const std::size_t copy_cols = std::min(columns_, cols);
    for (std::size_t r = 0; r < copy_rows; ++r) {
      for (std::size_t c = 0; c < copy_cols; ++c) {
        next[r * cols + c] = data_[r * columns_ + c];
      }
    }
    rows_ = rows;
    columns_ = cols;
    data_ = std::move(next);
  }

  Data& operator()(std::size_t row, std::size_t col) {
    return data_[row * columns_ + col];
  }

  const Data& operator()(std::size_t row, std::size_t col) const {
    return data_[row * columns_ + col];
  }

 private:
  std::size_t rows_ = 0;
  std::size_t columns_ = 0;
  std::vector<Data> data_;
};

template <typename Data>
class Munkres {
 public:
  // Solves the minimum-weight bipartite assignment problem in O(n^3) time
  // using potentials and shortest augmenting paths (Jonker-Volgenant /
  // Hungarian potential reduction). Matched positions are marked with 0 and
  // unmatched positions with -1.
  void solve(Matrix<Data>& m) const {
    const std::size_t orig_rows = m.rows();
    const std::size_t orig_cols = m.columns();
    const std::size_t n = std::max(orig_rows, orig_cols);
    if (n == 0) {
      return;
    }

    double finite_max = 0.0;
    bool has_finite = false;
    for (std::size_t r = 0; r < orig_rows; ++r) {
      for (std::size_t c = 0; c < orig_cols; ++c) {
        const double v = static_cast<double>(m(r, c));
        if (std::isfinite(v)) {
          finite_max = has_finite ? std::max(finite_max, v) : v;
          has_finite = true;
        }
      }
    }
    const double pad_cost = has_finite ? (finite_max + 1.0) : 0.0;

    std::vector<std::vector<double>> a(n + 1, std::vector<double>(n + 1, pad_cost));
    for (std::size_t r = 0; r < orig_rows; ++r) {
      for (std::size_t c = 0; c < orig_cols; ++c) {
        const double v = static_cast<double>(m(r, c));
        a[r + 1][c + 1] = std::isfinite(v) ? v : pad_cost;
      }
    }

    constexpr double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> u(n + 1, 0.0);
    std::vector<double> v(n + 1, 0.0);
    std::vector<std::size_t> p(n + 1, 0);
    std::vector<std::size_t> way(n + 1, 0);

    for (std::size_t i = 1; i <= n; ++i) {
      p[0] = i;
      std::size_t j0 = 0;
      std::vector<double> minv(n + 1, kInf);
      std::vector<bool> used(n + 1, false);
      do {
        used[j0] = true;
        const std::size_t i0 = p[j0];
        double delta = kInf;
        std::size_t j1 = 0;
        for (std::size_t j = 1; j <= n; ++j) {
          if (!used[j]) {
            const double cur = a[i0][j] - u[i0] - v[j];
            if (cur < minv[j]) {
              minv[j] = cur;
              way[j] = j0;
            }
            if (minv[j] < delta) {
              delta = minv[j];
              j1 = j;
            }
          }
        }
        for (std::size_t j = 0; j <= n; ++j) {
          if (used[j]) {
            u[p[j]] += delta;
            v[j] -= delta;
          } else {
            minv[j] -= delta;
          }
        }
        j0 = j1;
      } while (p[j0] != 0);

      do {
        const std::size_t j1 = way[j0];
        p[j0] = p[j1];
        j0 = j1;
      } while (j0 != 0);
    }

    std::vector<std::size_t> row_to_col(n + 1, 0);
    for (std::size_t j = 1; j <= n; ++j) {
      row_to_col[p[j]] = j;
    }

    for (std::size_t r = 0; r < orig_rows; ++r) {
      for (std::size_t c = 0; c < orig_cols; ++c) {
        m(r, c) = (row_to_col[r + 1] == c + 1) ? static_cast<Data>(0) : static_cast<Data>(-1);
      }
    }
  }
};
