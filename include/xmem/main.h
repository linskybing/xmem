// A program's main around its body: an exception that escapes the body is printed and ends the program with status 1.
#pragma once
#include <cstdio>
#include <exception>

namespace xmem {

namespace detail {
inline int failed(const char* name, const std::exception& e)
{
    std::fprintf(stderr, "%s: %s\n", name, e.what());
    return 1;
}
}  // namespace detail
inline int guarded(const char* name, int (*body)(int, char**), int argc, char** argv)
{
    try {
        return body(argc, argv);
    } catch (const std::exception& e) {
        return detail::failed(name, e);
    }
}
inline int guarded(const char* name, int (*body)())
{
    try {
        return body();
    } catch (const std::exception& e) {
        return detail::failed(name, e);
    }
}

}  // namespace xmem
