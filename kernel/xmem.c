// xmem: bus addresses of a user mapping of GPU BAR1 (VRAM made host-visible through
// Vulkan), so a PCIe device such as an NVMe SSD can DMA straight into VRAM without
// nvidia_p2p_get_pages. /dev/xmem is root-only; XMEM_RW is a single MMIO access used
// by tests to stand in for a peer device.
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/uaccess.h>

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Bus addresses of VRAM mapped through GPU BAR1");

struct xmem_xlate { __u64 va, len, out; };      // out: user array of len / PAGE_SIZE bus addresses
struct xmem_rw { __u64 pa, val; __u32 write; };
#define XMEM_XLATE _IOW('x', 1, struct xmem_xlate)
#define XMEM_RW _IOWR('x', 2, struct xmem_rw)

static int xlate_page(unsigned long va, u64 *pa)
{
	struct vm_area_struct *vma;
	struct follow_pfnmap_args a = { .address = va };
	int rc = -EINVAL;

	mmap_read_lock(current->mm);
	vma = vma_lookup(current->mm, va);
	if (vma && (vma->vm_flags & (VM_IO | VM_PFNMAP))) {
		a.vma = vma;
		rc = follow_pfnmap_start(&a);
		if (!rc) {
			*pa = (u64)a.pfn << PAGE_SHIFT | (va & ~PAGE_MASK);
			follow_pfnmap_end(&a);
		}
	}
	mmap_read_unlock(current->mm);
	return rc;
}

static long xmem_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	if (cmd == XMEM_XLATE) {
		struct xmem_xlate x;
		u64 i, pa;
		int rc;

		if (copy_from_user(&x, (void __user *)arg, sizeof(x)) || !PAGE_ALIGNED(x.va) || !PAGE_ALIGNED(x.len))
			return -EINVAL;
		for (i = 0; i < x.len / PAGE_SIZE; i++) {
			rc = xlate_page(x.va + i * PAGE_SIZE, &pa);
			if (rc)
				return rc;
			if (put_user(pa, (u64 __user *)x.out + i))
				return -EFAULT;
		}
		return 0;
	}
	if (cmd == XMEM_RW) {
		struct xmem_rw r;
		void __iomem *p;

		if (copy_from_user(&r, (void __user *)arg, sizeof(r)) || (r.pa & 7))
			return -EINVAL;
		p = ioremap(r.pa & PAGE_MASK, PAGE_SIZE);
		if (!p)
			return -ENOMEM;
		if (r.write)
			writeq(r.val, p + (r.pa & ~PAGE_MASK));
		else
			r.val = readq(p + (r.pa & ~PAGE_MASK));
		iounmap(p);
		return copy_to_user((void __user *)arg, &r, sizeof(r)) ? -EFAULT : 0;
	}
	return -ENOTTY;
}

static const struct file_operations fops = { .owner = THIS_MODULE, .unlocked_ioctl = xmem_ioctl };
static struct miscdevice dev = { .minor = MISC_DYNAMIC_MINOR, .name = "xmem", .fops = &fops, .mode = 0600 };
module_misc_device(dev);
