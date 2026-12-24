#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace chime::json {

/// Minimal DOM JSON value used by the Fcitx5 host to decode `chime-ffi` JSON responses without
/// pulling in an external parser dependency.
class Value {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<Value> array;
    std::map<std::string, Value> object;

    [[nodiscard]] bool isNull() const { return type == Type::Null; }
    [[nodiscard]] bool isBool() const { return type == Type::Bool; }
    [[nodiscard]] bool isNumber() const { return type == Type::Number; }
    [[nodiscard]] bool isString() const { return type == Type::String; }
    [[nodiscard]] bool isArray() const { return type == Type::Array; }
    [[nodiscard]] bool isObject() const { return type == Type::Object; }

    /// Returns a member of an object (or `nullptr` when absent / not an object).
    [[nodiscard]] const Value *find(std::string_view key) const;
    [[nodiscard]] std::string stringOr(std::string_view key, const std::string &fallback = {}) const;
    [[nodiscard]] bool boolOr(std::string_view key, bool fallback = false) const;
    [[nodiscard]] double numberOr(std::string_view key, double fallback = 0.0) const;
    [[nodiscard]] std::int64_t intOr(std::string_view key, std::int64_t fallback = 0) const;
    [[nodiscard]] std::uint64_t uintOr(std::string_view key, std::uint64_t fallback = 0) const;
};

/// Parses one complete JSON document. Returns `std::nullopt` on malformed input.
std::optional<Value> parse(std::string_view text);

/// Serializes a JSON value back into compact UTF-8 text accepted by `chime_set_config_json`.
std::string dump(const Value &value);

} // namespace chime::json
