// SPDX-License-Identifier: MIT
#include <ecc_placeopt/liberty_dont_use.h>

#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <tuple>

namespace ecc_placeopt {
namespace {

bool is_ident_char(unsigned char ch) {
  return std::isalnum(ch) || ch == '_' || ch == '$' || ch == '.' || ch == '/' || ch == '[' ||
         ch == ']' || ch == '-';
}

bool is_truthy_liberty_bool(std::string_view tok) {
  if (tok == "1") return true;
  if (tok.size() != 4) return false;
  return (std::tolower(static_cast<unsigned char>(tok[0])) == 't' &&
          std::tolower(static_cast<unsigned char>(tok[1])) == 'r' &&
          std::tolower(static_cast<unsigned char>(tok[2])) == 'u' &&
          std::tolower(static_cast<unsigned char>(tok[3])) == 'e');
}

bool read_file_text(const std::filesystem::path& path, std::string& out) {
  out.clear();
  if (path.extension() == ".gz") {
    gzFile gz = gzopen(path.c_str(), "rb");
    if (!gz) return false;
    char buf[65536];
    int n = 0;
    while ((n = gzread(gz, buf, sizeof(buf))) > 0) {
      out.append(buf, static_cast<std::size_t>(n));
    }
    const int err = gzclose(gz);
    return n >= 0 && err == Z_OK;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  in.seekg(0, std::ios::end);
  const auto sz = in.tellg();
  if (sz > 0) out.reserve(static_cast<std::size_t>(sz));
  in.seekg(0, std::ios::beg);
  out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  return !in.bad();
}

struct Token {
  enum Kind { kIdent, kString, kPunct } kind = kPunct;
  std::string text;
};

// Lightweight streaming tokenizer for Liberty files that skips comments (`/* */`, `//`)
// and line continuations (`\`), yielding identifiers, unquoted strings, and punctuation.
class LibertyLexer {
 public:
  explicit LibertyLexer(const std::string& src) : src_(src) {}

  bool next(Token& tok) {
    const std::size_t n = src_.size();
    while (pos_ < n) {
      const unsigned char ch = static_cast<unsigned char>(src_[pos_]);
      if (std::isspace(ch)) {
        ++pos_;
        continue;
      }
      if (ch == '\\' && pos_ + 1 < n && (src_[pos_ + 1] == '\n' || src_[pos_ + 1] == '\r')) {
        ++pos_;
        if (src_[pos_] == '\r' && pos_ + 1 < n && src_[pos_ + 1] == '\n') ++pos_;
        ++pos_;
        continue;
      }
      if (ch == '/' && pos_ + 1 < n && src_[pos_ + 1] == '*') {
        pos_ += 2;
        while (pos_ + 1 < n && !(src_[pos_] == '*' && src_[pos_ + 1] == '/')) ++pos_;
        pos_ = std::min(n, pos_ + 2);
        continue;
      }
      if (ch == '/' && pos_ + 1 < n && src_[pos_ + 1] == '/') {
        pos_ += 2;
        while (pos_ < n && src_[pos_] != '\n') ++pos_;
        continue;
      }
      if (ch == '"') {
        ++pos_;
        tok.kind = Token::kString;
        tok.text.clear();
        while (pos_ < n && src_[pos_] != '"') {
          if (src_[pos_] == '\\' && pos_ + 1 < n) {
            ++pos_;
            if (src_[pos_] == '\n' || src_[pos_] == '\r') {
              if (src_[pos_] == '\r' && pos_ + 1 < n && src_[pos_ + 1] == '\n') ++pos_;
              ++pos_;
              continue;
            }
          }
          tok.text.push_back(src_[pos_++]);
        }
        if (pos_ < n && src_[pos_] == '"') ++pos_;
        return true;
      }
      if (is_ident_char(ch)) {
        const std::size_t start = pos_;
        while (pos_ < n && is_ident_char(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        tok.kind = Token::kIdent;
        tok.text.assign(src_.data() + start, pos_ - start);
        return true;
      }
      tok.kind = Token::kPunct;
      tok.text.assign(1, src_[pos_++]);
      return true;
    }
    return false;
  }

 private:
  const std::string& src_;
  std::size_t pos_ = 0;
};

LibertyDontUseSet parse_single_liberty(const std::filesystem::path& path) {
  LibertyDontUseSet res;
  std::string text;
  if (!read_file_text(path, text) || text.empty()) return res;

  LibertyLexer lex(text);
  Token tok;
  int brace_depth = 0;
  bool in_cell = false;
  int cell_depth = -1;
  std::string current_cell;

  // Pending attribute state at direct cell body depth (`in_cell && brace_depth == cell_depth`).
  enum class PendingAttr { kNone, kDontUse, kDontTouch };
  PendingAttr pending_attr = PendingAttr::kNone;
  bool saw_colon = false;

  // Pending `cell ( <name> ) {` header state at library top level (`brace_depth == 1`).
  enum class CellHdr { kNone, kSawCell, kSawLParen, kSawName, kSawRParen };
  CellHdr cell_hdr = CellHdr::kNone;
  std::string pending_cell_name;

  while (lex.next(tok)) {
    if (tok.kind == Token::kPunct) {
      const char p = tok.text[0];
      if (p == '{') {
        ++brace_depth;
        if (!in_cell && cell_hdr == CellHdr::kSawRParen && brace_depth == 2) {
          in_cell = true;
          cell_depth = brace_depth;
          current_cell = pending_cell_name;
        }
        cell_hdr = CellHdr::kNone;
        pending_attr = PendingAttr::kNone;
        saw_colon = false;
        continue;
      }
      if (p == '}') {
        if (brace_depth > 0) --brace_depth;
        if (in_cell && brace_depth < cell_depth) {
          in_cell = false;
          cell_depth = -1;
          current_cell.clear();
        }
        cell_hdr = CellHdr::kNone;
        pending_attr = PendingAttr::kNone;
        saw_colon = false;
        continue;
      }
      if (!in_cell && brace_depth == 1) {
        if (p == '(' && cell_hdr == CellHdr::kSawCell) {
          cell_hdr = CellHdr::kSawLParen;
          continue;
        }
        if (p == ')' && cell_hdr == CellHdr::kSawName) {
          cell_hdr = CellHdr::kSawRParen;
          continue;
        }
        cell_hdr = CellHdr::kNone;
        continue;
      }
      if (in_cell && brace_depth == cell_depth) {
        if (p == ':' && pending_attr != PendingAttr::kNone && !saw_colon) {
          saw_colon = true;
          continue;
        }
        pending_attr = PendingAttr::kNone;
        saw_colon = false;
      }
      continue;
    }

    if (!in_cell && brace_depth == 1) {
      if (tok.kind == Token::kIdent && tok.text == "cell") {
        cell_hdr = CellHdr::kSawCell;
        pending_cell_name.clear();
      } else if (cell_hdr == CellHdr::kSawLParen) {
        pending_cell_name = tok.text;
        cell_hdr = CellHdr::kSawName;
      } else {
        cell_hdr = CellHdr::kNone;
      }
      continue;
    }

    if (in_cell && brace_depth == cell_depth) {
      if (pending_attr != PendingAttr::kNone && saw_colon) {
        if (is_truthy_liberty_bool(tok.text)) {
          if (pending_attr == PendingAttr::kDontUse) {
            res.dont_use_cells.insert(current_cell);
          } else if (pending_attr == PendingAttr::kDontTouch) {
            res.dont_touch_cells.insert(current_cell);
          }
        }
        pending_attr = PendingAttr::kNone;
        saw_colon = false;
      } else if (tok.kind == Token::kIdent) {
        if (tok.text == "dont_use") {
          pending_attr = PendingAttr::kDontUse;
          saw_colon = false;
        } else if (tok.text == "dont_touch") {
          pending_attr = PendingAttr::kDontTouch;
          saw_colon = false;
        } else {
          pending_attr = PendingAttr::kNone;
          saw_colon = false;
        }
      } else {
        pending_attr = PendingAttr::kNone;
        saw_colon = false;
      }
    }
  }
  return res;
}

using CacheKey = std::tuple<std::string, uintmax_t, int64_t>;

std::mutex& cache_mutex() {
  static std::mutex m;
  return m;
}

std::map<CacheKey, LibertyDontUseSet>& cache_store() {
  static std::map<CacheKey, LibertyDontUseSet> store;
  return store;
}

}  // namespace

LibertyDontUseSet scan_liberty_dont_use_cells(const std::vector<std::filesystem::path>& lib_paths) {
  LibertyDontUseSet combined;
  for (const auto& raw_path : lib_paths) {
    if (raw_path.empty()) continue;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(raw_path, ec) || ec) continue;
    const auto canon = std::filesystem::weakly_canonical(raw_path, ec);
    const std::string key_path = ec ? raw_path.string() : canon.string();
    const uintmax_t fsize = std::filesystem::file_size(raw_path, ec);
    if (ec) continue;
    const auto ftime = std::filesystem::last_write_time(raw_path, ec);
    const int64_t mtime_ns = ec ? 0 : static_cast<int64_t>(ftime.time_since_epoch().count());
    const CacheKey key{key_path, fsize, mtime_ns};

    LibertyDontUseSet per_file;
    bool hit = false;
    {
      std::lock_guard<std::mutex> lock(cache_mutex());
      const auto it = cache_store().find(key);
      if (it != cache_store().end()) {
        per_file = it->second;
        hit = true;
      }
    }
    if (!hit) {
      per_file = parse_single_liberty(raw_path);
      std::lock_guard<std::mutex> lock(cache_mutex());
      cache_store()[key] = per_file;
    }
    combined.dont_use_cells.insert(per_file.dont_use_cells.begin(), per_file.dont_use_cells.end());
    combined.dont_touch_cells.insert(per_file.dont_touch_cells.begin(), per_file.dont_touch_cells.end());
  }
  return combined;
}

LibertyDontUseSet scan_liberty_dont_use_cells(const std::vector<std::string>& lib_paths) {
  std::vector<std::filesystem::path> paths;
  paths.reserve(lib_paths.size());
  for (const auto& p : lib_paths) {
    if (!p.empty()) paths.emplace_back(p);
  }
  return scan_liberty_dont_use_cells(paths);
}

bool wildcard_match_cell_name(std::string_view pattern, std::string_view name) {
  std::size_t pi = 0, ni = 0, star = std::string_view::npos, match = 0;
  while (ni < name.size()) {
    if (pi < pattern.size() && (pattern[pi] == '?' || pattern[pi] == name[ni])) {
      ++pi;
      ++ni;
    } else if (pi < pattern.size() && pattern[pi] == '*') {
      star = pi++;
      match = ni;
    } else if (star != std::string_view::npos) {
      pi = star + 1;
      ni = ++match;
    } else {
      return false;
    }
  }
  while (pi < pattern.size() && pattern[pi] == '*') ++pi;
  return pi == pattern.size();
}

}  // namespace ecc_placeopt
