#pragma once
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <utility>

#include "recall.h"

namespace vsearch {

class result_dump {
public:
    ~result_dump() { discard(); }

    void open(const std::string& path, uint64_t warm, uint64_t batches, uint64_t batch_size,
              uint64_t blocks, uint64_t candidates, unsigned top_k)
    {
        if (path.empty()) return;
        target_ = path;
        if (std::filesystem::exists(std::filesystem::symlink_status(target_)))
            throw std::runtime_error("result dump already exists: " + path);
        std::filesystem::path staging = path + ".partial";
        if (!std::filesystem::create_directory(staging))
            throw std::runtime_error("result dump staging directory already exists: " + staging.string());
        staging_ = std::move(staging);
        out_.exceptions(std::ios::failbit | std::ios::badbit);
        out_.imbue(std::locale::classic());
        out_.open(staging_ / "dump.tsv", std::ios::binary);
        out_ << "vsearch-results-v1\t" << warm << '\t' << batches << '\t' << batch_size << '\t' << blocks
             << '\t' << candidates << '\t' << top_k << '\n';
        out_ << std::setprecision(std::numeric_limits<double>::max_digits10);
    }

    explicit operator bool() const { return out_.is_open(); }

    void query(uint64_t batch, uint64_t block, uint64_t q, bool warm, const int64_t* cand, size_t r,
               const int64_t* top, const float* distances, size_t k, score recall)
    {
        out_ << batch << '\t' << block << '\t' << q << '\t' << (warm ? 'W' : 'M');
        ids(cand, r);
        ids(top, k);
        out_ << '\t' << std::hex << std::setfill('0');
        static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559, "expected IEEE-754 FP32");
        for (size_t i = 0; i < k; ++i) {
            uint32_t bits;
            std::memcpy(&bits, distances + i, sizeof(bits));
            if (i) out_ << ',';
            out_ << std::setw(8) << bits;
        }
        out_ << std::dec;
        missing(cand, r);
        missing(top, k);
        out_ << '\t' << recall.by_id << '\t' << recall.with_ties << '\n';
    }

    void finish()
    {
        out_ << "end\n";
        out_.close();
        // Publish only after close succeeds. A hard link also refuses an output path
        // claimed by a concurrent writer between open() and finish().
        std::filesystem::create_hard_link(staging_ / "dump.tsv", target_);
        discard();
    }

private:
    void discard() noexcept
    {
        if (staging_.empty()) return;
        try {
            out_.exceptions(std::ios::goodbit);
            if (out_.is_open()) out_.close();
            std::error_code ignored;
            std::filesystem::remove(staging_ / "dump.tsv", ignored);
            std::filesystem::remove(staging_, ignored);
            staging_.clear();
        } catch (...) {
            // A failed dump remains under the partial path.
        }
    }

    void ids(const int64_t* values, size_t n)
    {
        out_ << '\t';
        for (size_t i = 0; i < n; ++i) {
            if (i) out_ << ',';
            out_ << values[i];
        }
    }

    void missing(const int64_t* values, size_t n)
    {
        out_ << '\t';
        bool first = true;
        for (size_t i = 0; i < n; ++i) {
            if (values[i] != -1) continue;
            if (!first) out_ << ',';
            out_ << i;
            first = false;
        }
    }

    std::ofstream out_;
    std::filesystem::path target_, staging_;
};

}  // namespace vsearch
