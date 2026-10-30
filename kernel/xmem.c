// xmem: pins VRAM exported as a POSIX fd (cuMemExportToShareableHandle) with
// nvidia_p2p_get_pages_fd (0002 patch) and returns its BAR1 bus addresses, so a PCIe
// device such as an NVMe SSD can DMA straight into VRAM. Pins last until the file is
// closed. /dev/xmem is root-only; XMEM_RW is a single MMIO access used by tests to
// stand in for a peer device.
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include "nv-p2p.h"

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Pin exported VRAM for peer DMA through GPU BAR1");

struct xmem_pin { __s32 fd; __u32 entries; __u64 len, out; };  // out: user array of len / 64 KiB bus addresses
struct xmem_rw { __u64 pa, val; __u32 write; };
#define XMEM_PIN _IOWR('x', 1, struct xmem_pin)
#define XMEM_RW _IOWR('x', 2, struct xmem_rw)

struct pin { struct list_head link; struct nvidia_p2p_page_table *pt; };
struct pins { struct mutex lock; struct list_head list; };

static int xmem_open(struct inode *inode, struct file *f)
{
	struct pins *p = kzalloc(sizeof(*p), GFP_KERNEL);

	if (!p)
		return -ENOMEM;
	mutex_init(&p->lock);
	INIT_LIST_HEAD(&p->list);
	f->private_data = p;
	return 0;
}

static int xmem_release(struct inode *inode, struct file *f)
{
	struct pins *p = f->private_data;
	struct pin *pin, *tmp;

	list_for_each_entry_safe(pin, tmp, &p->list, link) {
		nvidia_p2p_put_pages_persistent(0, pin->pt, 0);
		kfree(pin);
	}
	kfree(p);
	return 0;
}

static long xmem_pin(struct pins *p, struct xmem_pin __user *arg)
{
	struct xmem_pin x;
	struct pin *pin;
	u32 i;
	int rc;

	if (copy_from_user(&x, arg, sizeof(x)))
		return -EFAULT;
	pin = kzalloc(sizeof(*pin), GFP_KERNEL);
	if (!pin)
		return -ENOMEM;
	rc = nvidia_p2p_get_pages_fd(x.fd, 0, x.len, &pin->pt);
	if (rc) {
		kfree(pin);
		return rc;
	}
	if (!NVIDIA_P2P_PAGE_TABLE_VERSION_COMPATIBLE(pin->pt) || pin->pt->page_size != NVIDIA_P2P_PAGE_SIZE_64KB)
		rc = -EOPNOTSUPP;
	for (i = 0; !rc && i < pin->pt->entries; i++)
		if (put_user(pin->pt->pages[i]->physical_address, (u64 __user *)x.out + i))
			rc = -EFAULT;
	x.entries = pin->pt->entries;
	if (!rc && copy_to_user(arg, &x, sizeof(x)))
		rc = -EFAULT;
	if (rc) {
		nvidia_p2p_put_pages_persistent(0, pin->pt, 0);
		kfree(pin);
		return rc;
	}
	mutex_lock(&p->lock);
	list_add(&pin->link, &p->list);
	mutex_unlock(&p->lock);
	return 0;
}

static long xmem_rw(struct xmem_rw __user *arg)
{
	struct xmem_rw r;
	void __iomem *m;

	if (copy_from_user(&r, arg, sizeof(r)) || (r.pa & 7))
		return -EINVAL;
	m = ioremap(r.pa & PAGE_MASK, PAGE_SIZE);
	if (!m)
		return -ENOMEM;
	if (r.write)
		writeq(r.val, m + (r.pa & ~PAGE_MASK));
	else
		r.val = readq(m + (r.pa & ~PAGE_MASK));
	iounmap(m);
	return copy_to_user(arg, &r, sizeof(r)) ? -EFAULT : 0;
}

static long xmem_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	if (cmd == XMEM_PIN)
		return xmem_pin(f->private_data, (void __user *)arg);
	if (cmd == XMEM_RW)
		return xmem_rw((void __user *)arg);
	return -ENOTTY;
}

static const struct file_operations fops = {
	.owner = THIS_MODULE, .open = xmem_open, .release = xmem_release, .unlocked_ioctl = xmem_ioctl,
};
static struct miscdevice dev = { .minor = MISC_DYNAMIC_MINOR, .name = "xmem", .fops = &fops, .mode = 0600 };
module_misc_device(dev);
