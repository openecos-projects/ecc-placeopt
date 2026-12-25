#include "json_compat.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace ecc_placeopt::config::json_compat {

bool truthy(const Json& value) {
  switch (value.type()) {
    case Json::value_t::null:
      return false;
    case Json::value_t::boolean:
      return value.get<bool>();
    case Json::value_t::number_integer:
      return value.get<int64_t>() != 0;
    case Json::value_t::number_unsigned:
      return value.get<uint64_t>() != 0;
    case Json::value_t::number_float:
      return value.get<double>() != 0.0;
    case Json::value_t::string:
      return !value.get_ref<const std::string&>().empty();
    case Json::value_t::array:
    case Json::value_t::object:
      return !value.empty();
    default:
      return true;
  }
}

std::string strip(const std::string& value) {
  auto begin = std::find_if_not(value.begin(), value.end(), [](unsigned char c) { return std::isspace(c); });
  auto end = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char c) { return std::isspace(c); }).base();
  return begin < end ? std::string(begin, end) : std::string();
}

std::string strip_lower(const std::string& value) {
  std::string out = strip(value);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
  return out;
}

std::optional<double> to_float(const Json& value) {
  switch (value.type()) {
    case Json::value_t::boolean:
      return value.get<bool>() ? 1.0 : 0.0;
    case Json::value_t::number_integer:
    case Json::value_t::number_unsigned:
    case Json::value_t::number_float:
      return value.get<double>();
    case Json::value_t::string: {
      std::string text = strip_lower(value.get<std::string>());
      std::string body = text;
      bool negative = false;
      if (!body.empty() && (body[0] == '+' || body[0] == '-')) {
        negative = body[0] == '-';
        body = body.substr(1);
      }
      if (body == "inf" || body == "infinity") {
        return negative ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
      }
      if (body == "nan") {
        return std::numeric_limits<double>::quiet_NaN();
      }
      if (text.empty() || text.find_first_of("xp") != std::string::npos) {
        return std::nullopt;
      }
      char* end = nullptr;
      errno = 0;
      double parsed = std::strtod(text.c_str(), &end);
      if (end == text.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(parsed)) {
        return std::nullopt;
      }
      return parsed;
    }
    default:
      return std::nullopt;
  }
}

std::string to_str(const Json& value) {
  if (value.is_string()) {
    return value.get<std::string>();
  }
  if (value.is_null()) {
    return "None";
  }
  if (value.is_boolean()) {
    return value.get<bool>() ? "True" : "False";
  }
  return value.dump();
}

bool equal(const Json& left, const Json& right) {
  if (left.is_number() || left.is_boolean()) {
    if (!(right.is_number() || right.is_boolean())) {
      return false;
    }
    return *to_float(left) == *to_float(right);
  }
  if (left.is_object() && right.is_object()) {
    if (left.size() != right.size()) {
      return false;
    }
    for (auto it = left.begin(); it != left.end(); ++it) {
      auto other = right.find(it.key());
      if (other == right.end() || !equal(it.value(), *other)) {
        return false;
      }
    }
    return true;
  }
  if (left.is_array() && right.is_array()) {
    if (left.size() != right.size()) {
      return false;
    }
    for (std::size_t i = 0; i < left.size(); ++i) {
      if (!equal(left[i], right[i])) {
        return false;
      }
    }
    return true;
  }
  return left == right;
}

std::string repr(const Json& value) {
  if (value.is_string()) {
    return "'" + value.get<std::string>() + "'";
  }
  return to_str(value);
}

}  // namespace ecc_placeopt::config::json_compat
