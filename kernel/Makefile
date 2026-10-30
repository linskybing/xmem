# make NVSRC=<open-gpu-kernel-modules 595.112.07 with 0002 applied, built> -> xmem.ko
# make nvme KSRC=<linux-7.3 source> -> nvme/*.ko with reserved_queues (0001 patch), Linux keeps the SSD
obj-m := xmem.o
ccflags-y := -I$(NVSRC)/kernel-open/nvidia
KDIR ?= /lib/modules/$(shell uname -r)/build
all:
	test -f "$(NVSRC)/kernel-open/Module.symvers"
	$(MAKE) -C $(KDIR) M=$(CURDIR) KBUILD_EXTRA_SYMBOLS=$(NVSRC)/kernel-open/Module.symvers modules
nvme:
	test -n "$(KSRC)"
	rm -rf nvme && cp -r $(KSRC)/drivers/nvme/host nvme
	patch -d nvme -p4 < 0001-nvme-pci-reserve-io-queues.patch
	$(MAKE) -C $(KDIR) M=$(CURDIR)/nvme modules
clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
	rm -rf nvme
