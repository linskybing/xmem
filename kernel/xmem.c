// xmem: lets a GPU drive NVMe I/O queues that Linux reserved for it (0001 patch), with data
// landing in VRAM. Per open file it pins VRAM exported as a POSIX fd (0002 patch) and host
// pages, returns their bus addresses, and creates queue pairs whose rings lie in that pinned
// memory. Closing the file deletes the queues before unpinning anything. /dev/xmem is root-only;
// XMEM_RW is a single MMIO access used by tests to stand in for a peer device.
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include "nv-p2p.h"

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("NVMe queues driven by a GPU, with data in VRAM");

int nvme_pci_peer_queue(struct pci_dev *pdev, u16 qid, u16 depth, dma_addr_t sq, dma_addr_t cq);

struct xmem_pin { __s32 fd; __u32 entries; __u64 len, out; };    // out: len / 64 KiB bus addresses
struct xmem_host { __u64 va, len, out; };                       // out: len / 4 KiB bus addresses
struct xmem_queue { __u32 pci; __u16 qid, depth; __u64 sq, cq; };  // pci: domain << 16 | bus << 8 | devfn
struct xmem_rw { __u64 pa, val; __u32 write; };
#define XMEM_PIN _IOWR('x', 1, struct xmem_pin)
#define XMEM_RW _IOWR('x', 2, struct xmem_rw)
#define XMEM_HOST _IOW('x', 3, struct xmem_host)
#define XMEM_QUEUE _IOW('x', 4, struct xmem_queue)
#define VRAM_PAGE (64 << 10)

struct res { struct list_head link; void (*release)(struct res *); };  // released newest first
struct vram { struct res r; struct nvidia_p2p_page_table *pt; };
struct host { struct res r; unsigned long n; struct page *pages[]; };
struct queue { struct res r; struct pci_dev *pdev; u16 qid, depth; };
struct file_state { struct mutex lock; struct list_head res; };

static void vram_release(struct res *r)
{
	nvidia_p2p_put_pages_persistent(0, container_of(r, struct vram, r)->pt, 0);
}

static void host_release(struct res *r)
{
	struct host *h = container_of(r, struct host, r);

	unpin_user_pages(h->pages, h->n);
}

static void queue_release(struct res *r)
{
	struct queue *q = container_of(r, struct queue, r);

	nvme_pci_peer_queue(q->pdev, q->qid, q->depth, 0, 0);
	pci_dev_put(q->pdev);
}

static void track(struct file_state *s, struct res *r, void (*release)(struct res *))
{
	r->release = release;
	mutex_lock(&s->lock);
	list_add(&r->link, &s->res);
	mutex_unlock(&s->lock);
}

// Is [addr, addr + len) inside one page this file pinned?
static bool pinned(struct file_state *s, u64 addr, u64 len)
{
	struct res *r;
	u64 i, base;

	list_for_each_entry(r, &s->res, link) {
		if (r->release == vram_release) {
			struct nvidia_p2p_page_table *pt = container_of(r, struct vram, r)->pt;

			for (i = 0; i < pt->entries; i++) {
				base = pt->pages[i]->physical_address;
				if (addr >= base && addr + len <= base + VRAM_PAGE)
					return true;
			}
		} else if (r->release == host_release) {
			struct host *h = container_of(r, struct host, r);

			for (i = 0; i < h->n; i++) {
				base = page_to_phys(h->pages[i]);
				if (addr >= base && addr + len <= base + PAGE_SIZE)
					return true;
			}
		}
	}
	return false;
}

static int xmem_open(struct inode *inode, struct file *f)
{
	struct file_state *s = kzalloc(sizeof(*s), GFP_KERNEL);

	if (!s)
		return -ENOMEM;
	mutex_init(&s->lock);
	INIT_LIST_HEAD(&s->res);
	f->private_data = s;
	return 0;
}

static int xmem_release(struct inode *inode, struct file *f)
{
	struct file_state *s = f->private_data;
	struct res *r, *tmp;

	list_for_each_entry_safe(r, tmp, &s->res, link) {
		r->release(r);
		kvfree(r);
	}
	kfree(s);
	return 0;
}

static long xmem_pin(struct file_state *s, struct xmem_pin __user *arg)
{
	struct xmem_pin x;
	struct vram *v;
	u32 i;
	int rc;

	if (copy_from_user(&x, arg, sizeof(x)))
		return -EFAULT;
	v = kzalloc(sizeof(*v), GFP_KERNEL);
	if (!v)
		return -ENOMEM;
	rc = nvidia_p2p_get_pages_fd(x.fd, 0, x.len, &v->pt);
	if (rc) {
		kfree(v);
		return rc;
	}
	if (!NVIDIA_P2P_PAGE_TABLE_VERSION_COMPATIBLE(v->pt) || v->pt->page_size != NVIDIA_P2P_PAGE_SIZE_64KB)
		rc = -EOPNOTSUPP;
	for (i = 0; !rc && i < v->pt->entries; i++)
		if (put_user(v->pt->pages[i]->physical_address, (u64 __user *)x.out + i))
			rc = -EFAULT;
	x.entries = v->pt->entries;
	if (!rc && copy_to_user(arg, &x, sizeof(x)))
		rc = -EFAULT;
	if (rc) {
		vram_release(&v->r);
		kfree(v);
		return rc;
	}
	track(s, &v->r, vram_release);
	return 0;
}

static long xmem_host(struct file_state *s, struct xmem_host __user *arg)
{
	struct xmem_host x;
	struct host *h;
	unsigned long i;
	long got;

	if (copy_from_user(&x, arg, sizeof(x)) || !x.len || !PAGE_ALIGNED(x.va) || !PAGE_ALIGNED(x.len))
		return -EINVAL;
	h = kvzalloc(struct_size(h, pages, x.len >> PAGE_SHIFT), GFP_KERNEL);
	if (!h)
		return -ENOMEM;
	h->n = x.len >> PAGE_SHIFT;
	got = pin_user_pages_fast(x.va, h->n, FOLL_WRITE | FOLL_LONGTERM, h->pages);
	if (got != h->n) {
		if (got > 0)
			unpin_user_pages(h->pages, got);
		kvfree(h);
		return got < 0 ? got : -EFAULT;
	}
	// shortcut: physical address = DMA address only with the IOMMU off or in passthrough; dma_map_page
	// for the attached controller when the IOMMU must stay on.
	for (i = 0; i < h->n; i++)
		if (put_user(page_to_phys(h->pages[i]), (u64 __user *)x.out + i)) {
			host_release(&h->r);
			kvfree(h);
			return -EFAULT;
		}
	track(s, &h->r, host_release);
	return 0;
}

static long xmem_queue(struct file_state *s, struct xmem_queue __user *arg)
{
	struct xmem_queue x;
	struct queue *q;
	bool ok;
	int rc;

	if (copy_from_user(&x, arg, sizeof(x)))
		return -EFAULT;
	mutex_lock(&s->lock);
	ok = pinned(s, x.sq, (u64)x.depth * 64) && pinned(s, x.cq, (u64)x.depth * 16);
	mutex_unlock(&s->lock);
	if (!ok)
		return -EINVAL;
	q = kzalloc(sizeof(*q), GFP_KERNEL);
	if (!q)
		return -ENOMEM;
	q->pdev = pci_get_domain_bus_and_slot(x.pci >> 16, x.pci >> 8 & 0xff, x.pci & 0xff);
	q->qid = x.qid;
	q->depth = x.depth;
	rc = q->pdev ? nvme_pci_peer_queue(q->pdev, x.qid, x.depth, x.sq, x.cq) : -ENODEV;
	if (rc) {
		pci_dev_put(q->pdev);
		kfree(q);
		return rc;
	}
	track(s, &q->r, queue_release);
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
	void __user *p = (void __user *)arg;

	switch (cmd) {
	case XMEM_PIN: return xmem_pin(f->private_data, p);
	case XMEM_HOST: return xmem_host(f->private_data, p);
	case XMEM_QUEUE: return xmem_queue(f->private_data, p);
	case XMEM_RW: return xmem_rw(p);
	}
	return -ENOTTY;
}

static const struct file_operations fops = {
	.owner = THIS_MODULE, .open = xmem_open, .release = xmem_release, .unlocked_ioctl = xmem_ioctl,
};
static struct miscdevice dev = { .minor = MISC_DYNAMIC_MINOR, .name = "xmem", .fops = &fops, .mode = 0600 };
module_misc_device(dev);
