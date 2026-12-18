// A read path: puts one batch's vectors in VRAM (the read phase), where the re-rank finds them by offsets() (pages.h).
#pragma once
#include <cstdint>

#include "pages.h"

namespace vsearch {

struct reader {
    virtual ~reader() = default;
    virtual place where() const { return place::pages; }
    // The plan's vectors in VRAM and visible to kernels when it returns; dev_page: the plan's page list in VRAM.
    virtual void read(const plan& p, const uint64_t* dev_page) = 0;
    virtual const char* base() const = 0;  // the VRAM the offsets point into
    uint64_t drive_bytes = 0, host_bytes = 0;  // the last read's bytes from the drive, and payload bytes through host RAM
};

// A reader the overlapped run (VSEARCH_PIPELINE=2) can use: it holds two batches, slot k's vectors at destination(k),
// and read_slot() runs on the pipeline's read thread while the other slot is searched or re-ranked.
struct slotted_reader : reader {
    struct read_bytes { uint64_t drive, host; };
    virtual char* destination(unsigned slot) const = 0;
    // dev_page: the plan's page list in VRAM, uploaded only when needs_device_pages()
    virtual read_bytes read_slot(const plan& p, const uint64_t* dev_page, unsigned slot) = 0;
    virtual bool needs_device_pages() const { return false; }
};

}  // namespace vsearch
