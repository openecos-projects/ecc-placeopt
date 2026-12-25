#pragma once

#include <cmath>
#include <cstdint>
#include "timing_math.h"

template <typename scalar_t>
struct TimingLutTable {
  const scalar_t *values, *trans, *caps;
  const int64_t *trans_dims, *cap_dims;
  int rows, value_stride, trans_stride, cap_stride;
};

template <typename scalar_t>
struct TimingLutQuery {
  scalar_t value, dt, dc;
};

template <typename scalar_t>
TIMING_INLINE int timingLutBracket(const scalar_t* axis, int count, scalar_t x) {
  if (count <= 12) {
    int lo = 0;
    for (int i = 0; i < count; ++i) lo += !(x < axis[i]);
    return max(1, min(lo, count - 1));
  }
  int lo = 0, hi = count;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (x < axis[mid]) hi = mid;
    else lo = mid + 1;
  }
  return max(1, min(lo, count - 1));
}

template <typename scalar_t>
TIMING_INLINE TimingLutQuery<scalar_t> timingLutQuery(
    TimingLutTable<scalar_t> table, int64_t row, scalar_t t, scalar_t c,
    bool extrapolate_1d = false) {
  if (row < 0) row += table.rows;
  TIMING_ASSERT(row >= 0 && row < table.rows);
  const int nt = table.trans_dims[row], nc = table.cap_dims[row];
  scalar_t value = 0, dt = 0, dc = 0;
  const scalar_t* v = table.values + row * table.value_stride;
  const scalar_t* tx = table.trans + row * table.trans_stride;
  const scalar_t* cx = table.caps + row * table.cap_stride;
  if (nt <= 1 && nc <= 1) {
    if (nt > 0 || nc > 0) value = v[0];
  } else if (nt <= 1 || nc <= 1) {
    const bool use_trans = nt > 1;
    const scalar_t x = use_trans ? t : c;
    const scalar_t* axis = use_trans ? tx : cx;
    const int hi = timingLutBracket(axis, use_trans ? nt : nc, x), lo = hi - 1;
    const scalar_t interval = axis[hi] - axis[lo];
    value = v[lo];
    if (fabs(static_cast<double>(interval)) >= 1e-12) {
      const scalar_t position = (x - axis[lo]) / interval;
      const scalar_t fraction = extrapolate_1d ? position : max(scalar_t(0), min(scalar_t(1), position));
      value += fraction * (v[hi] - v[lo]);
      const scalar_t slope = extrapolate_1d || (x >= axis[lo] && x <= axis[hi])
          ? (v[hi] - v[lo]) / interval : scalar_t(0);
      if (use_trans) dt = slope;
      else dc = slope;
    }
  } else {
    const int th = timingLutBracket(tx, nt, t), tl = th - 1;
    const int ch = timingLutBracket(cx, nc, c), cl = ch - 1;
    const scalar_t t0 = tx[tl], t1 = tx[th], c0 = cx[cl], c1 = cx[ch];
    const scalar_t v00 = v[tl * nc + cl], v01 = v[tl * nc + ch];
    const scalar_t v10 = v[th * nc + cl], v11 = v[th * nc + ch];
    const scalar_t ti = t1 - t0, ci = c1 - c0;
    const bool td = fabs(static_cast<double>(ti)) < 1e-12;
    const bool cd = fabs(static_cast<double>(ci)) < 1e-12;
    if (td && cd) value = v00;
    else if (td) {
      dc = (v01 - v00) / ci;
      value = v00 + (c - c0) * dc;
    } else if (cd) {
      dt = (v10 - v00) / ti;
      value = v00 + (t - t0) * dt;
    } else {
      const scalar_t denom = ti * ci;
      const scalar_t wa = (t1 - t) * (c1 - c);
      const scalar_t wb = (t1 - t) * (c - c0);
      const scalar_t wc = (t - t0) * (c1 - c);
      const scalar_t wd = (t - t0) * (c - c0);
      value = (v00 * wa + v01 * wb + v10 * wc + v11 * wd) / denom;
      dt = ((v10 - v00) * (c1 - c) + (v11 - v01) * (c - c0)) / denom;
      dc = ((v01 - v00) * (t1 - t) + (v11 - v10) * (t - t0)) / denom;
    }
  }
  const bool finite = isfinite(value);
  return {finite ? value : scalar_t(0), finite ? dt : scalar_t(0), finite ? dc : scalar_t(0)};
}

template <typename scalar_t>
TIMING_INLINE scalar_t timingLutQueryValue(
    TimingLutTable<scalar_t> table, int64_t row, scalar_t t, scalar_t c,
    bool extrapolate_1d = false) {
  if (row < 0) row += table.rows;
  TIMING_ASSERT(row >= 0 && row < table.rows);
  const int nt = table.trans_dims[row], nc = table.cap_dims[row];
  scalar_t value = 0;
  const scalar_t* v = table.values + row * table.value_stride;
  const scalar_t* tx = table.trans + row * table.trans_stride;
  const scalar_t* cx = table.caps + row * table.cap_stride;
  if (nt <= 1 && nc <= 1) {
    if (nt > 0 || nc > 0) value = v[0];
  } else if (nt <= 1 || nc <= 1) {
    const bool use_trans = nt > 1;
    const scalar_t x = use_trans ? t : c;
    const scalar_t* axis = use_trans ? tx : cx;
    const int hi = timingLutBracket(axis, use_trans ? nt : nc, x), lo = hi - 1;
    const scalar_t interval = axis[hi] - axis[lo];
    value = v[lo];
    if (fabs(static_cast<double>(interval)) >= 1e-12) {
      const scalar_t position = (x - axis[lo]) / interval;
      const scalar_t fraction = extrapolate_1d ? position : max(scalar_t(0), min(scalar_t(1), position));
      value += fraction * (v[hi] - v[lo]);
    }
  } else {
    const int th = timingLutBracket(tx, nt, t), tl = th - 1;
    const int ch = timingLutBracket(cx, nc, c), cl = ch - 1;
    const scalar_t t0 = tx[tl], t1 = tx[th], c0 = cx[cl], c1 = cx[ch];
    const scalar_t v00 = v[tl * nc + cl], v01 = v[tl * nc + ch];
    const scalar_t v10 = v[th * nc + cl], v11 = v[th * nc + ch];
    const scalar_t ti = t1 - t0, ci = c1 - c0;
    const bool td = fabs(static_cast<double>(ti)) < 1e-12;
    const bool cd = fabs(static_cast<double>(ci)) < 1e-12;
    if (td && cd) value = v00;
    else if (td) value = v00 + (c - c0) * ((v01 - v00) / ci);
    else if (cd) value = v00 + (t - t0) * ((v10 - v00) / ti);
    else {
      const scalar_t denom = ti * ci;
      const scalar_t wa = (t1 - t) * (c1 - c);
      const scalar_t wb = (t1 - t) * (c - c0);
      const scalar_t wc = (t - t0) * (c1 - c);
      const scalar_t wd = (t - t0) * (c - c0);
      value = (v00 * wa + v01 * wb + v10 * wc + v11 * wd) / denom;
    }
  }
  return isfinite(value) ? value : scalar_t(0);
}

template <typename scalar_t>
TIMING_INLINE void timingLutQueryPairValue(
    TimingLutTable<scalar_t> a, TimingLutTable<scalar_t> b,
    int64_t row, scalar_t t, scalar_t c,
    scalar_t& out_a, scalar_t& out_b,
    bool extrapolate_1d = false) {
  int64_t ra = row < 0 ? row + a.rows : row;
  int64_t rb = row < 0 ? row + b.rows : row;
  const int nta = a.trans_dims[ra], nca = a.cap_dims[ra];
  const int ntb = b.trans_dims[rb], ncb = b.cap_dims[rb];
  if (nta > 1 && nca > 1 && nta == ntb && nca == ncb) {
    const scalar_t* txa = a.trans + ra * a.trans_stride;
    const scalar_t* cxa = a.caps + ra * a.cap_stride;
    const scalar_t* txb = b.trans + rb * b.trans_stride;
    const scalar_t* cxb = b.caps + rb * b.cap_stride;
    const int th = timingLutBracket(txa, nta, t), tl = th - 1;
    const int ch = timingLutBracket(cxa, nca, c), cl = ch - 1;
    if (txa[tl] == txb[tl] && txa[th] == txb[th]
        && cxa[cl] == cxb[cl] && cxa[ch] == cxb[ch]) {
      const scalar_t t0 = txa[tl], t1 = txa[th], c0 = cxa[cl], c1 = cxa[ch];
      const scalar_t* va = a.values + ra * a.value_stride;
      const scalar_t* vb = b.values + rb * b.value_stride;
      const int idx00 = tl * nca + cl, idx01 = tl * nca + ch;
      const int idx10 = th * nca + cl, idx11 = th * nca + ch;
      const scalar_t ti = t1 - t0, ci = c1 - c0;
      const bool td = fabs(static_cast<double>(ti)) < 1e-12;
      const bool cd = fabs(static_cast<double>(ci)) < 1e-12;
      scalar_t val_a = 0, val_b = 0;
      if (td && cd) {
        val_a = va[idx00];
        val_b = vb[idx00];
      } else if (td) {
        const scalar_t frac = (c - c0) / ci;
        val_a = va[idx00] + (va[idx01] - va[idx00]) * frac;
        val_b = vb[idx00] + (vb[idx01] - vb[idx00]) * frac;
      } else if (cd) {
        const scalar_t frac = (t - t0) / ti;
        val_a = va[idx00] + (va[idx10] - va[idx00]) * frac;
        val_b = vb[idx00] + (vb[idx10] - vb[idx00]) * frac;
      } else {
        const scalar_t denom = ti * ci;
        const scalar_t dt1 = t1 - t, dt0 = t - t0;
        const scalar_t dc1 = c1 - c, dc0 = c - c0;
        const scalar_t wa = dt1 * dc1;
        const scalar_t wb = dt1 * dc0;
        const scalar_t wc = dt0 * dc1;
        const scalar_t wd = dt0 * dc0;
        const scalar_t inv_denom = scalar_t(1) / denom;
        val_a = (va[idx00] * wa + va[idx01] * wb + va[idx10] * wc + va[idx11] * wd) * inv_denom;
        val_b = (vb[idx00] * wa + vb[idx01] * wb + vb[idx10] * wc + vb[idx11] * wd) * inv_denom;
      }
      out_a = isfinite(val_a) ? val_a : scalar_t(0);
      out_b = isfinite(val_b) ? val_b : scalar_t(0);
      return;
    }
  }
  out_a = timingLutQueryValue(a, row, t, c, extrapolate_1d);
  out_b = timingLutQueryValue(b, row, t, c, extrapolate_1d);
}
