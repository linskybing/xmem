#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

#include "data.h"
#include "diagnostics.h"

static void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template <class Operation>
static void rejects(Operation operation)
{
    try {
        operation();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("invalid input was accepted");
}

static void bytes_file(const std::filesystem::path& path, const uint32_t* words, size_t count)
{
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.write(reinterpret_cast<const char*>(words), count * sizeof(uint32_t));
}

static void binary_readers(const std::filesystem::path& root)
{
    const auto q = root / "queries.fbin";
    const auto t = root / "truth.bin";
    const uint32_t queries[] = {2, 1, 0x3f800000, 0x80000000};
    const uint32_t truth[] = {2, 1, 13, 31, 0x3f800000, 0x00000000};
    bytes_file(q, queries, 4);
    bytes_file(t, truth, 6);
    const auto matrix = vsearch::read_fbin(q.string());
    const auto reference = vsearch::read_truth(t.string());
    require(matrix.n == 2 && matrix.dim == 1 && matrix.v[0] == 1 && matrix.v[1] == 0, "fbin compatibility");
    require(reference.nq == 2 && reference.k == 1 && reference.id[1] == 31 &&
            reference.dist[0] == 1 && reference.dist[1] == 0, "truth compatibility");

    const uint32_t q_overflow[] = {0x80000000, 0x80000000};
    const uint32_t t_overflow[] = {0x80000000, 0x40000000};
    bytes_file(q, q_overflow, 2);
    bytes_file(t, t_overflow, 2);
    rejects([&] { vsearch::read_fbin(q.string()); });
    rejects([&] { vsearch::read_truth(t.string()); });
    rejects([] { vsearch::layout l(uint64_t{1} << 62); });
    const auto maximum = std::numeric_limits<uint64_t>::max();
    require(vsearch::layout(96).pages(maximum) == maximum / 10 + 1, "packed page count overflow");
}

static void result_dumps(const std::filesystem::path& root)
{
    const auto complete = root / "complete.tsv";
    const auto aborted = root / "aborted.tsv";
    const auto partial = root / "aborted.tsv.partial";
    const auto collision = root / "collision.tsv";
    const int64_t ids[] = {1, 2, 3, -1};
    const uint32_t bits[] = {0x80000000, 0xff800000, 0x7f800000, 0x7fc00069};
    float values[4];
    std::memcpy(values, bits, sizeof bits);
    const auto write = [&](vsearch::result_dump& dump, const std::filesystem::path& path) {
        dump.open(path.string(), 0, 1, 1, 1, 4, 4);
        dump.query(0, 0, 0, false, ids, 4, ids, values, 4, {});
    };

    {
        vsearch::result_dump dump;
        write(dump, aborted);
        require(!std::filesystem::exists(aborted) && std::filesystem::exists(partial), "partial dump was published");
    }
    require(!std::filesystem::exists(aborted) && !std::filesystem::exists(partial), "partial dump cleanup failed");
    {
        vsearch::result_dump dump;
        write(dump, complete);
        dump.finish();
    }
    std::ifstream input(complete, std::ios::binary);
    const std::string encoded((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    require(encoded == "vsearch-results-v1\t0\t1\t1\t1\t4\t4\n"
                       "0\t0\t0\tM\t1,2,3,-1\t1,2,3,-1\t80000000,ff800000,7f800000,7fc00069\t3\t3\t0\t0\n"
                       "end\n", "dump format or FP32 encoding changed");
    rejects([&] { vsearch::result_dump dump; write(dump, complete); });
    {
        vsearch::result_dump dump;
        write(dump, collision);
        std::ofstream(collision) << "another writer";
        rejects([&] { dump.finish(); });
    }
    std::ifstream other(collision);
    std::string line;
    std::getline(other, line);
    require(line == "another writer", "dump overwrote another writer");
}

int main(int argc, char** argv)
{
    if (argc != 2) return 2;
    try {
        const auto root = std::filesystem::path(argv[1]);
        if (!std::filesystem::create_directory(root)) throw std::runtime_error("test output directory already exists");
        binary_readers(root);
        result_dumps(root);
        std::puts("PASS binary reader bounds, dump encoding and atomic publication");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
