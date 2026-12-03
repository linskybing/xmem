// xmem path registry: a plugin's file ends in XMEM_PATH("name", type), type an unqualified class name with a
// constructor type(config&) that takes (erases) the keys it uses; open_path() builds one by name and refuses keys nobody
// took. Registration runs during static initialisation, before main. Paths are compiled into the application, so a
// plugin keeps its own repository and licence and needs no ABI.
// Configuration: XMEM_PATHS="name:key=value,key=value;name:...", one entry per path instance, read only by entry points
// (paths_from_env); values hold no ',' or ';'. The entries named `resources` are not paths: they hold the capacities and
// alone rates of the resource model (xmem/split/model.h), which the entry point passes on as the string paths_spec().
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xmem/path.h"

namespace xmem {

using path_factory = std::unique_ptr<path> (*)(config&);

inline std::map<std::string, path_factory>& path_types()
{
    static std::map<std::string, path_factory> types;  // filled before main, read-only after
    return types;
}

inline bool add_path_type(const char* name, path_factory make)
{
    if (!path_types().emplace(name, make).second) {  // static initialisation: no one could catch an exception
        std::fprintf(stderr, "xmem: path type \"%s\" registered twice\n", name);
        std::abort();
    }
    return true;
}

#define XMEM_PATH(name, type)                                                                                         \
    inline const bool xmem_path_registered_##type = ::xmem::add_path_type(                                            \
        name, [](::xmem::config& c) -> std::unique_ptr<::xmem::path> { return std::make_unique<type>(c); })

inline std::string path_type_names()
{
    std::string s;
    for (const auto& t : path_types())
        s += (s.empty() ? "" : ", ") + t.first;
    return s.empty() ? "none" : s;
}

// Not open(): unqualified calls of ::open inside namespace xmem (host.h) would find it first.
inline std::unique_ptr<path> open_path(const std::string& name, config c)
{
    const auto t = path_types().find(name);
    if (t == path_types().end())
        throw std::invalid_argument("xmem: no path type \"" + name + "\"; registered: " + path_type_names());
    std::unique_ptr<path> p = t->second(c);
    if (!c.empty()) {
        std::string keys;
        for (const auto& kv : c)
            keys += (keys.empty() ? "" : ", ") + kv.first;
        throw std::invalid_argument("xmem: path \"" + name + "\": unknown key(s) " + keys);
    }
    return p;
}

inline std::vector<std::string> split_nonempty(const std::string& s, char sep)
{
    std::vector<std::string> out;
    for (size_t at = 0, end; at <= s.size(); at = end + 1) {
        end = s.find(sep, at);
        end = end == std::string::npos ? s.size() : end;
        if (end > at)
            out.push_back(s.substr(at, end - at));
    }
    return out;
}

// "name:k=v,k=v;name" -> [(name, {k: v})]
inline std::vector<std::pair<std::string, config>> parse_paths(const std::string& spec)
{
    std::vector<std::pair<std::string, config>> paths;
    for (const std::string& entry : split_nonempty(spec, ';')) {
        const size_t colon = entry.find(':');
        const std::string name = entry.substr(0, colon);
        if (name.empty())
            throw std::invalid_argument("xmem: path entry \"" + entry + "\" has no name");
        config c;
        for (const std::string& kv : split_nonempty(colon == std::string::npos ? "" : entry.substr(colon + 1), ',')) {
            const size_t eq = kv.find('=');
            if (eq == 0 || eq == std::string::npos || !c.emplace(kv.substr(0, eq), kv.substr(eq + 1)).second)
                throw std::invalid_argument("xmem: path \"" + name + "\": bad or repeated key=value \"" + kv + "\"");
        }
        paths.emplace_back(name, std::move(c));
    }
    return paths;
}

// For entry points only: XMEM_PATHS ("" when unset), and its path entries (the `resources` entries left out).
inline std::string paths_spec()
{
    const char* s = std::getenv("XMEM_PATHS");
    return s ? s : "";
}

inline std::vector<std::pair<std::string, config>> paths_from_env()
{
    auto entries = parse_paths(paths_spec());
    entries.erase(std::remove_if(entries.begin(), entries.end(), [](const auto& e) { return e.first == "resources"; }),
                  entries.end());
    return entries;
}

// Takes key from c; absent: def.
inline std::string take_str(config& c, const std::string& key, const std::string& def)
{
    const auto it = c.find(key);
    if (it == c.end())
        return def;
    std::string v = std::move(it->second);
    c.erase(it);
    return v;
}

// Takes key from c as an unsigned decimal or 0x number; absent: def; present but empty, signed, spaced or too large: throws.
inline uint64_t take_u64(config& c, const std::string& key, uint64_t def)
{
    if (!c.count(key))
        return def;
    const std::string v = take_str(c, key, "");
    char* end = nullptr;
    errno = 0;
    const int base = v.rfind("0x", 0) == 0 || v.rfind("0X", 0) == 0 ? 16 : 10;  // base 0 would read 0100 as octal
    const unsigned long long x = v.empty() || v[0] < '0' || v[0] > '9' ? 0 : std::strtoull(v.c_str(), &end, base);
    if (!end || *end || errno == ERANGE)
        throw std::invalid_argument("xmem: " + key + "=" + v + " is not an unsigned number");
    return x;
}

// Takes key from c as a finite number (1e9 and 34.3e9 allowed); absent: def; present but not a number: throws.
inline double take_f64(config& c, const std::string& key, double def)
{
    if (!c.count(key))
        return def;
    const std::string v = take_str(c, key, "");
    char* end = nullptr;
    errno = 0;
    const double x = v.empty() || std::isspace(static_cast<unsigned char>(v[0])) ? 0 : std::strtod(v.c_str(), &end);
    if (!end || *end || errno == ERANGE || !std::isfinite(x))
        throw std::invalid_argument("xmem: " + key + "=" + v + " is not a number");
    return x;
}

// "a+b*2" -> {{"a", 1}, {"b", 2}}
inline std::vector<use> parse_uses(const std::string& s)
{
    std::vector<use> uses;
    if (s.empty())
        throw std::invalid_argument("xmem: empty uses (a path declares at least one resource)");
    for (size_t at = 0, end = 0; end < s.size(); at = end + 1) {
        end = std::min(s.find('+', at), s.size());
        const std::string item = s.substr(at, end - at);
        const size_t star = item.find('*');
        use u{item.substr(0, star), 1};
        char* e = nullptr;
        if (star != std::string::npos)
            u.per_byte = std::strtod(item.c_str() + star + 1, &e);
        if (u.resource.empty() || (e && (*e || !(u.per_byte > 0))) || (end + 1 == s.size()))  // also "a+"
            throw std::invalid_argument("xmem: bad use \"" + item + "\" in \"" + s + "\"");
        uses.push_back(u);
    }
    return uses;
}

}  // namespace xmem
