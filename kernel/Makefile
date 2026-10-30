# make            -> xmem.ko (bus addresses of BAR1-mapped VRAM)
# make nvme KSRC=<linux-7.3 source> -> nvme/*.ko with reserved_queues (0001 patch), Linux keeps the SSD
obj-m := xmem.o
KDIR ?= /lib/modules/$(shell uname -r)/build
all:
	$(MAKE) -C $(KDIR) M=$(CURDIR) modules
nvme:
	test -n "$(KSRC)"
	rm -rf nvme && cp -r $(KSRC)/drivers/nvme/host nvme
	patch -d nvme -p4 < 0001-nvme-pci-reserve-io-queues.patch
	$(MAKE) -C $(KDIR) M=$(CURDIR)/nvme modules
clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
	rm -rf nvme
