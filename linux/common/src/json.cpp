#include "json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <system_error>

namespace chime::json {
namespace {

constexpr int kMaxDepth = 64;

class Parser {
public:
    explicit Parser(std::string_view input) : input_(input) {}

    std::optional<Value> parseDocument() {
        // Tolerate a UTF-8 BOM just in case a host/tool rewrote a fixture.
        if (input_.size() >= 3 && static_cast<unsigned char>(input_[0]) == 0xEF &&
            static_cast<unsigned char>(input_[1]) == 0xBB &&
            static_cast<unsigned char>(input_[2]) == 0xBF) {
            pos_ = 3;
        }
        skipWhitespace();
        auto value = parseValue();
        if (!value) {
            return std::nullopt;
        }
        skipWhitespace();
        if (pos_ != input_.size()) {
            return std::nullopt;
        }
        return value;
    }

private:
    void skipWhitespace() {
        while (pos_ < input_.size()) {
            const char c = input_[pos_];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                break;
            }
            ++pos_;
        }
    }

    [[nodiscard]] bool consume(char expected) {
        if (pos_ < input_.size() && input_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    [[nodiscard]] bool consumeLiteral(std::string_view literal) {
        if (input_.substr(pos_, literal.size()) == literal) {
            pos_ += literal.size();
            return true;
        }
        return false;
    }

    std::optional<Value> parseValue() {
        if (pos_ >= input_.size()) {
            return std::nullopt;
        }
        switch (input_[pos_]) {
        case '{':
            return parseObject();
        case '[':
            return parseArray();
        case '"': {
            Value value;
            value.type = Value::Type::String;
            if (!parseString(&value.string)) {
                return std::nullopt;
            }
            return value;
        }
        case 't': {
            if (!consumeLiteral("true")) {
                return std::nullopt;
            }
            Value value;
            value.type = Value::Type::Bool;
            value.boolean = true;
            return value;
        }
        case 'f': {
            if (!consumeLiteral("false")) {
                return std::nullopt;
            }
            Value value;
            value.type = Value::Type::Bool;
            value.boolean = false;
            return value;
        }
        case 'n': {
            if (!consumeLiteral("null")) {
                return std::nullopt;
            }
            return Value{};
        }
        default:
            return parseNumber();
        }
    }

    std::optional<Value> parseObject() {
        if (depth_ >= kMaxDepth || !consume('{')) {
            return std::nullopt;
        }
        ++depth_;
        Value value;
        value.type = Value::Type::Object;
        skipWhitespace();
        if (consume('}')) {
            --depth_;
            return value;
        }
        while (true) {
            skipWhitespace();
            std::string key;
            if (!parseString(&key)) {
                return std::nullopt;
            }
            skipWhitespace();
            if (!consume(':')) {
                return std::nullopt;
            }
            skipWhitespace();
            auto member = parseValue();
            if (!member) {
                return std::nullopt;
            }
            value.object.insert_or_assign(std::move(key), std::move(*member));
            skipWhitespace();
            if (consume(',')) {
                continue;
            }
            if (consume('}')) {
                --depth_;
                return value;
            }
            return std::nullopt;
        }
    }

    std::optional<Value> parseArray() {
        if (depth_ >= kMaxDepth || !consume('[')) {
            return std::nullopt;
        }
        ++depth_;
        Value value;
        value.type = Value::Type::Array;
        skipWhitespace();
        if (consume(']')) {
            --depth_;
            return value;
        }
        while (true) {
            skipWhitespace();
            auto element = parseValue();
            if (!element) {
                return std::nullopt;
            }
            value.array.push_back(std::move(*element));
            skipWhitespace();
            if (consume(',')) {
                continue;
            }
            if (consume(']')) {
                --depth_;
                return value;
            }
            return std::nullopt;
        }
    }

    static void appendUtf8(std::string &out, std::uint32_t codePoint) {
        if (codePoint <= 0x7F) {
            out.push_back(static_cast<char>(codePoint));
        } else if (codePoint <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (codePoint >> 6)));
            out.push_back(static_cast<char>(0x80 | (codePoint & 0x3F)));
        } else if (codePoint <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (codePoint >> 12)));
            out.push_back(static_cast<char>(0x80 | ((codePoint >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (codePoint & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (codePoint >> 18)));
            out.push_back(static_cast<char>(0x80 | ((codePoint >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((codePoint >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (codePoint & 0x3F)));
        }
    }

    bool parseHex4(std::uint32_t *out) {
        if (pos_ + 4 > input_.size()) {
            return false;
        }
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = input_[pos_++];
            value <<= 4;
            if (c >= '0' && c <= '9') {
                value |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value |= static_cast<std::uint32_t>(10 + c - 'a');
            } else if (c >= 'A' && c <= 'F') {
                value |= static_cast<std::uint32_t>(10 + c - 'A');
            } else {
                return false;
            }
        }
        *out = value;
        return true;
    }

    bool parseString(std::string *out) {
        if (!consume('"')) {
            return false;
        }
        out->clear();
        while (pos_ < input_.size()) {
            const unsigned char c = static_cast<unsigned char>(input_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos_ >= input_.size()) {
                    return false;
                }
                const char esc = input_[pos_++];
                switch (esc) {
                case '"':
                    out->push_back('"');
                    break;
                case '\\':
                    out->push_back('\\');
                    break;
                case '/':
                    out->push_back('/');
                    break;
                case 'b':
                    out->push_back('\b');
                    break;
                case 'f':
                    out->push_back('\f');
                    break;
                case 'n':
                    out->push_back('\n');
                    break;
                case 'r':
                    out->push_back('\r');
                    break;
                case 't':
                    out->push_back('\t');
                    break;
                case 'u': {
                    std::uint32_t codePoint = 0;
                    if (!parseHex4(&codePoint)) {
                        return false;
                    }
                    if (codePoint >= 0xD800 && codePoint <= 0xDBFF) {
                        if (pos_ + 2 > input_.size() || input_[pos_] != '\\' ||
                            input_[pos_ + 1] != 'u') {
                            return false;
                        }
                        pos_ += 2;
                        std::uint32_t low = 0;
                        if (!parseHex4(&low) || low < 0xDC00 || low > 0xDFFF) {
                            return false;
                        }
                        codePoint = 0x10000 + ((codePoint - 0xD800) << 10) + (low - 0xDC00);
                    } else if (codePoint >= 0xDC00 && codePoint <= 0xDFFF) {
                        return false;
                    }
                    appendUtf8(*out, codePoint);
                    break;
                }
                default:
                    return false;
                }
                continue;
            }
            if (c < 0x20) {
                return false;
            }
            out->push_back(static_cast<char>(c));
        }
        return false;
    }

    std::optional<Value> parseNumber() {
        const std::size_t start = pos_;
        if (pos_ < input_.size() && input_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= input_.size()) {
            return std::nullopt;
        }
        if (input_[pos_] == '0') {
            ++pos_;
        } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return std::nullopt;
        }
        if (pos_ < input_.size() && input_[pos_] == '.') {
            ++pos_;
            const std::size_t fractionStart = pos_;
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
            if (pos_ == fractionStart) {
                return std::nullopt;
            }
        }
        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) {
                ++pos_;
            }
            const std::size_t exponentStart = pos_;
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
            if (pos_ == exponentStart) {
                return std::nullopt;
            }
        }
        const std::string token(input_.substr(start, pos_ - start));
        double parsed = 0.0;
        const auto [end, error] =
            std::from_chars(token.data(), token.data() + token.size(), parsed);
        if (error != std::errc() || end != token.data() + token.size() ||
            !std::isfinite(parsed)) {
            return std::nullopt;
        }
        Value value;
        value.type = Value::Type::Number;
        value.number = parsed;
        return value;
    }

    std::string_view input_;
    std::size_t pos_ = 0;
    int depth_ = 0;
};

} // namespace

const Value *Value::find(std::string_view key) const {
    if (type != Type::Object) {
        return nullptr;
    }
    const auto it = object.find(std::string(key));
    if (it == object.end()) {
        return nullptr;
    }
    return &it->second;
}

std::string Value::stringOr(std::string_view key, const std::string &fallback) const {
    const Value *member = find(key);
    if (!member || !member->isString()) {
        return fallback;
    }
    return member->string;
}

bool Value::boolOr(std::string_view key, bool fallback) const {
    const Value *member = find(key);
    if (!member || !member->isBool()) {
        return fallback;
    }
    return member->boolean;
}

double Value::numberOr(std::string_view key, double fallback) const {
    const Value *member = find(key);
    if (!member || !member->isNumber()) {
        return fallback;
    }
    return member->number;
}

std::int64_t Value::intOr(std::string_view key, std::int64_t fallback) const {
    const Value *member = find(key);
    if (!member || !member->isNumber()) {
        return fallback;
    }
    return static_cast<std::int64_t>(member->number);
}

std::uint64_t Value::uintOr(std::string_view key, std::uint64_t fallback) const {
    const Value *member = find(key);
    if (!member || !member->isNumber() || member->number < 0.0) {
        return fallback;
    }
    return static_cast<std::uint64_t>(member->number);
}

std::optional<Value> parse(std::string_view text) {
    Parser parser(text);
    return parser.parseDocument();
}

namespace {

void dumpString(const std::string &text, std::string &out) {
    out.push_back('"');
    for (const unsigned char c : text) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
}

void dumpValue(const Value &value, std::string &out) {
    switch (value.type) {
    case Value::Type::Null:
        out += "null";
        break;
    case Value::Type::Bool:
        out += value.boolean ? "true" : "false";
        break;
    case Value::Type::Number: {
        const double number = value.number;
        if (std::isfinite(number) && number == std::trunc(number) && std::fabs(number) < 9.0e15) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.0f", number);
            out += buf;
        } else if (std::isfinite(number)) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", number);
            out += buf;
        } else {
            out += "0";
        }
        break;
    }
    case Value::Type::String:
        dumpString(value.string, out);
        break;
    case Value::Type::Array:
        out.push_back('[');
        for (std::size_t i = 0; i < value.array.size(); ++i) {
            if (i > 0) {
                out.push_back(',');
            }
            dumpValue(value.array[i], out);
        }
        out.push_back(']');
        break;
    case Value::Type::Object: {
        out.push_back('{');
        bool first = true;
        for (const auto &entry : value.object) {
            if (!first) {
                out.push_back(',');
            }
            first = false;
            dumpString(entry.first, out);
            out.push_back(':');
            dumpValue(entry.second, out);
        }
        out.push_back('}');
        break;
    }
    }
}

} // namespace

std::string dump(const Value &value) {
    std::string out;
    out.reserve(512);
    dumpValue(value, out);
    return out;
}

} // namespace chime::json
