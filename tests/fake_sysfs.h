// A fake sysfs tree in a temporary directory: devices/<path> directories and bus/pci/devices/<bdf> symlinks to them.
#pragma once

#include <unistd.h>

#include <filesystem>
#include <string>

class fake_sysfs {
public:
    fake_sysfs() : root_(std::filesystem::temp_directory_path() / ("xmem-sysfs-" + std::to_string(getpid()) + "-" + std::to_string(count_++)))
    {
        std::filesystem::remove_all(root_);
        std::filesystem::create_directories(root_ / "bus/pci/devices");
    }
    ~fake_sysfs() { std::filesystem::remove_all(root_); }
    fake_sysfs(const fake_sysfs&) = delete;
    fake_sysfs& operator=(const fake_sysfs&) = delete;

    const std::filesystem::path& root() const { return root_; }

    // rel: "pci0000:00/0000:00:01.1/0000:01:00.0", the bridges down to the device; each PCI device gets its symlink
    void device(const std::string& rel)
    {
        namespace fs = std::filesystem;
        fs::create_directories(root_ / "devices" / rel);
        fs::path at;
        for (const fs::path& part : fs::path(rel)) {
            at /= part;
            const fs::path link = root_ / "bus/pci/devices" / part;
            if (part.string().find('.') != std::string::npos && !fs::exists(link))
                fs::create_directory_symlink(fs::path("../../../devices") / at, link);
        }
    }

private:
    inline static int count_ = 0;
    std::filesystem::path root_;
};
