# make NVSRC=<open-gpu-kernel-modules 595.112.07 with 0002, built> KSRC=<linux-7.3 source>
#   -> nvme/nvme.ko, nvme/nvme-core.ko (0001: reserved_queues, nvme_pci_peer_queue) and xmem.ko
obj-m := xmem.o
# STOCK=1: stock nvidia.ko (no 0002), NVSRC = its source dir holding nvidia/nv-p2p.h and Module.symvers
ccflags-y := -I$(NVSRC)/kernel-open/nvidia -I$(NVSRC)/nvidia $(if $(STOCK),-DXMEM_STOCK_P2P)
KDIR ?= /lib/modules/$(shell uname -r)/build
.PHONY: all nvme clean
all: nvme
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules \
		KBUILD_EXTRA_SYMBOLS="$(NVSRC)/kernel-open/Module.symvers $(CURDIR)/nvme/Module.symvers"
nvme:
	test -f "$(NVSRC)/kernel-open/Module.symvers" && test -f "$(KSRC)/drivers/nvme/host/pci.c"
	rm -rf nvme && cp -r $(KSRC)/drivers/nvme/host nvme
	patch -d nvme -p4 < 0001-nvme-pci-reserve-io-queues.patch
	$(MAKE) -C $(KDIR) M=$(CURDIR)/nvme modules
clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
	rm -rf nvme
