# make NVSRC=<open-gpu-kernel-modules of the installed driver, with 0002, built> KSRC=<linux-7.3 source>
#   -> nvme/nvme.ko, nvme/nvme-core.ko (0001: reserved_queues, nvme_pci_peer_queue, nvme_pci_linux_queues) and xmem.ko,
#   which needs those two symbols: load the nvme modules built with it
obj-m := xmem.o
# STOCK=1: stock nvidia.ko (no 0002); NVSRC = its source dir holding nvidia/nv-p2p.h, NVSYM = its Module.symvers
# ALT=1: the patched nvme-pci as its own module xmem_nvme (driver name xmem_nvme, an empty device table, so it binds only by
#   driver_override, with no per-model quirks) beside a stock nvme.ko that stays loaded (a system that boots from NVMe); PATCH: the 0001 for KSRC
ccflags-y := -I$(NVSRC)/kernel-open/nvidia -I$(NVSRC)/nvidia $(if $(filter 1,$(STOCK)),-DXMEM_STOCK_P2P)
NVSYM ?= $(NVSRC)/kernel-open/Module.symvers
PATCH ?= 0001-nvme-pci-reserve-io-queues.patch
KDIR ?= /lib/modules/$(shell uname -r)/build
.PHONY: all nvme clean
all: nvme
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules \
		KBUILD_EXTRA_SYMBOLS="$(NVSYM) $(CURDIR)/nvme/Module.symvers"
nvme:
	test -f "$(NVSYM)" && test -f "$(KSRC)/drivers/nvme/host/pci.c"
	rm -rf nvme && cp -r $(KSRC)/drivers/nvme/host nvme
	patch -d nvme -p4 < $(PATCH)
ifeq ($(ALT),1)
	sed -i 's/^\t\.name\t\t= "nvme",/\t.name\t\t= "xmem_nvme",/; /^MODULE_DEVICE_TABLE(pci, nvme_id_table);/d; s/^static const struct pci_device_id nvme_id_table\[\] = {$$/&\n\t{ 0, },/' nvme/pci.c
	grep -q '"xmem_nvme"' nvme/pci.c
	printf 'obj-m := xmem_nvme.o\nxmem_nvme-y := pci.o\n' > nvme/Makefile
endif
	$(MAKE) -C $(KDIR) M=$(CURDIR)/nvme modules
clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
	rm -rf nvme
