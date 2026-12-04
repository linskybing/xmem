// xmem: lets a GPU drive NVMe I/O queues that Linux reserved for it (0001 patch), with data
// landing in VRAM. Per open file it pins VRAM exported as a POSIX fd (0002 patch) and host
// pages, returns their bus addresses, and creates queue pairs whose rings lie in that pinned
// memory. Addresses are mapped for the device named in the request (the SSD; with the IOMMU on these are
// IOVAs), or physical when none is named. Closing the file deletes the queues before unpinning anything.
// XMEM_ADOPT moves another file's VRAM pins into this one (a server taking over a client's pins: the addresses come
// from the kernel, and the pins and the queues that use them share one file).
// /dev/xmem is root-only;
// XMEM_RW is a single MMIO access used by tests to stand in for a peer device.
#include <linux/dma-mapping.h>
#include <linux/file.h>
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

// pci: domain << 16 | bus << 8 | devfn of the device that will DMA (0: physical addresses)
struct xmem_pin { __s32 fd; __u32 entries; __u64 len, out; __u32 pci, pad; __u64 va; };  // out: len / 64 KiB addresses
struct xmem_host { __u64 va, len, out; __u32 pci, pad; };                     // out: len / 4 KiB addresses
struct xmem_queue { __u32 pci; __u16 qid, depth; __u64 sq, cq; };  // pci: the controller
struct xmem_rw { __u64 pa, val; __u32 write; };
struct xmem_adopt { __s32 fd; __u32 pci; __u64 len, out; };  // fd: another /dev/xmem file; out: len / 64 KiB addresses
#define XMEM_PIN _IOWR('x', 1, struct xmem_pin)
#define XMEM_RW _IOWR('x', 2, struct xmem_rw)
#define XMEM_HOST _IOW('x', 3, struct xmem_host)
#define XMEM_QUEUE _IOW('x', 4, struct xmem_queue)
#define XMEM_ADOPT _IOW('x', 5, struct xmem_adopt)
#define VRAM_PAGE (64 << 10)

struct res { struct list_head link; void (*release)(struct res *); };  // released newest first
struct vram { struct res r; struct nvidia_p2p_page_table *pt; struct pci_dev *peer; struct nvidia_p2p_dma_mapping *map; u64 va; };
struct host { struct res r; unsigned long n; struct pci_dev *peer; dma_addr_t *dma; struct page *pages[]; };
struct queue { struct res r; struct pci_dev *pdev; u16 qid, depth; };
struct file_state { struct mutex lock; struct list_head res; };
static bool stuck;  // a peer queue could not be deleted: never unpin again, the SSD may still DMA there
static const struct file_operations fops;

static struct pci_dev *peer_of(u32 pci)
{
	return pci_get_domain_bus_and_slot(pci >> 16, pci >> 8 & 0xff, pci & 0xff);
}

static u64 vram_addr(struct vram *v, u32 i)
{
	return v->map ? v->map->dma_addresses[i] : v->pt->pages[i]->physical_address;
}

static u64 host_addr(struct host *h, unsigned long i)
{
	return h->dma ? h->dma[i] : page_to_phys(h->pages[i]);
}

static void vram_unpin(struct vram *v)
{
	if (v->map)
		nvidia_p2p_dma_unmap_pages(v->peer, v->pt, v->map);
	pci_dev_put(v->peer);
	nvidia_p2p_put_pages_persistent(v->va, v->pt, 0);
}

static void vram_release(struct res *r)
{
	if (!READ_ONCE(stuck))
		vram_unpin(container_of(r, struct vram, r));
}

static void host_unpin(struct host *h)
{
	unsigned long i;

	for (i = 0; h->dma && i < h->n && h->dma[i]; i++)  // 0: not mapped (a mapping failed there)
		dma_unmap_page(&h->peer->dev, h->dma[i], PAGE_SIZE, DMA_BIDIRECTIONAL);
	kvfree(h->dma);
	pci_dev_put(h->peer);
	unpin_user_pages(h->pages, h->n);
}

static void host_release(struct res *r)
{
	if (!READ_ONCE(stuck))
		host_unpin(container_of(r, struct host, r));
}

static void queue_release(struct res *r)
{
	struct queue *q = container_of(r, struct queue, r);

	if (nvme_pci_peer_queue(q->pdev, q->qid, q->depth, 0, 0)) {  // also after a reset dropped it: leak, stay safe
		WRITE_ONCE(stuck, true);
		pr_warn("xmem: queue %u not deleted; pinned memory is kept until reboot\n", q->qid);
	}
	pci_dev_put(q->pdev);
}

static void track(struct file_state *s, struct res *r, void (*release)(struct res *))
{
	r->release = release;
	mutex_lock(&s->lock);
	list_add(&r->link, &s->res);
	mutex_unlock(&s->lock);
}

static bool inside(u64 addr, u64 len, u64 base, u64 size)
{
	return addr >= base && addr - base <= size && len <= size - (addr - base);
}

// Is [addr, addr + len) inside one page this file pinned for peer (NULL: physical addresses)?
static bool pinned(struct file_state *s, u64 addr, u64 len, struct pci_dev *peer)
{
	struct res *r;
	u64 i, base;

	list_for_each_entry(r, &s->res, link) {
		if (r->release == vram_release) {
			struct vram *v = container_of(r, struct vram, r);

			for (i = 0; v->peer == peer && i < v->pt->entries; i++) {
				base = vram_addr(v, i);
				if (inside(addr, len, base, VRAM_PAGE))
					return true;
			}
		} else if (r->release == host_release) {
			struct host *h = container_of(r, struct host, r);

			for (i = 0; h->peer == peer && i < h->n; i++) {
				base = host_addr(h, i);
				if (inside(addr, len, base, PAGE_SIZE))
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
	int pass;

	for (pass = 0; pass < 2; pass++)  // queues first, whatever order they were made in: nothing they use is unpinned before
		list_for_each_entry_safe(r, tmp, &s->res, link)
			if ((r->release == queue_release) == !pass) {
				list_del(&r->link);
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
	if (!x.len || x.len % VRAM_PAGE)  // out holds len / 64 KiB addresses
		return -EINVAL;
	v = kzalloc(sizeof(*v), GFP_KERNEL);
	if (!v)
		return -ENOMEM;
#ifdef XMEM_STOCK_P2P  // stock nvidia.ko (data-center GPUs): pin by the caller's CUDA virtual address, no 0002 patch
	v->va = x.va;
	rc = nvidia_p2p_get_pages_persistent(x.va, x.len, &v->pt, 0);
#else
	rc = nvidia_p2p_get_pages_fd(x.fd, 0, x.len, &v->pt);
#endif
	if (rc) {
		kfree(v);
		return rc;
	}
	if (!NVIDIA_P2P_PAGE_TABLE_VERSION_COMPATIBLE(v->pt) || v->pt->page_size != NVIDIA_P2P_PAGE_SIZE_64KB ||
	    v->pt->entries != x.len / VRAM_PAGE)  // more would write past the caller's out
		rc = -EOPNOTSUPP;
	if (!rc && x.pci) {
		v->peer = peer_of(x.pci);
		rc = v->peer ? nvidia_p2p_dma_map_pages(v->peer, v->pt, &v->map) : -ENODEV;
		if (rc)
			v->map = NULL;
		else if (v->map->entries != v->pt->entries)  // one address per 64 KiB page is what callers index
			rc = -EOPNOTSUPP;
	}
	for (i = 0; !rc && i < v->pt->entries; i++)
		if (put_user(vram_addr(v, i), (u64 __user *)x.out + i))
			rc = -EFAULT;
	x.entries = v->pt->entries;
	if (!rc && copy_to_user(arg, &x, sizeof(x)))
		rc = -EFAULT;
	if (rc) {
		vram_unpin(v);  // also when stuck: no queue can use a pin that was never returned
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

	if (copy_from_user(&x, arg, sizeof(x)))
		return -EFAULT;
	if (!x.len || !PAGE_ALIGNED(x.va) || !PAGE_ALIGNED(x.len) || x.len >> PAGE_SHIFT > (INT_MAX - sizeof(struct host)) / sizeof(struct page *))
		return -EINVAL;  // kvzalloc stops at INT_MAX bytes; pin_user_pages_fast counts pages in an int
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
	if (x.pci) {
		h->peer = peer_of(x.pci);
		h->dma = h->peer ? kvcalloc(h->n, sizeof(*h->dma), GFP_KERNEL) : NULL;
		for (i = 0; h->dma && i < h->n; i++) {
			dma_addr_t a = dma_map_page(&h->peer->dev, h->pages[i], 0, PAGE_SIZE, DMA_BIDIRECTIONAL);

			if (dma_mapping_error(&h->peer->dev, a))
				break;
			h->dma[i] = a;
		}
		if (!h->dma || i < h->n) {
			const int rc = h->peer ? -ENOMEM : -ENODEV;

			host_unpin(h);
			kvfree(h);
			return rc;
		}
	}
	for (i = 0; i < h->n; i++)
		if (put_user(host_addr(h, i), (u64 __user *)x.out + i)) {
			host_unpin(h);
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
	if ((x.sq | x.cq) & (SZ_4K - 1))  // NVMe: queue bases are page-aligned
		return -EINVAL;
	q = kzalloc(sizeof(*q), GFP_KERNEL);
	if (!q)
		return -ENOMEM;
	q->pdev = peer_of(x.pci);
	q->qid = x.qid;
	q->depth = x.depth;
	mutex_lock(&s->lock);  // held until the queue is on the list: XMEM_ADOPT cannot move its pins away meanwhile
	ok = q->pdev && pinned(s, x.sq, (u64)x.depth * 64, q->pdev) && pinned(s, x.cq, (u64)x.depth * 16, q->pdev);
	rc = !q->pdev ? -ENODEV : !ok ? -EINVAL : q->pdev->class != PCI_CLASS_STORAGE_EXPRESS ? -ENODEV
	     : nvme_pci_peer_queue(q->pdev, x.qid, x.depth, x.sq, x.cq);
	if (!rc) {
		q->r.release = queue_release;
		list_add(&q->r.link, &s->res);
	}
	mutex_unlock(&s->lock);
	if (rc) {
		pci_dev_put(q->pdev);
		kfree(q);
	}
	return rc;
}

static long xmem_rw(struct file_state *s, struct xmem_rw __user *arg)
{
	struct xmem_rw r;
	void __iomem *m;
	bool ok;

	if (copy_from_user(&r, arg, sizeof(r)))
		return -EFAULT;
	if (r.pa & 7)
		return -EINVAL;
	mutex_lock(&s->lock);
	ok = pinned(s, r.pa, 8, NULL);  // never a register of another device
	mutex_unlock(&s->lock);
	if (!ok)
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

static u32 pci_of(struct pci_dev *d)
{
	return d ? (u32)pci_domain_nr(d->bus) << 16 | d->bus->number << 8 | d->devfn : 0;
}

// The VRAM pins of file x.fd, mapped for device x.pci and len bytes in all, move to this file; out gets their addresses
// in the order they were pinned. Host pages stay; a file with queues is refused (they may use the pins).
static long xmem_adopt(struct file_state *s, struct xmem_adopt __user *arg)
{
	struct xmem_adopt x;
	struct file *src;
	struct file_state *from;
	struct res *r, *tmp;
	LIST_HEAD(moved);
	u64 n = 0, k = 0;
	u32 i;
	long rc = 0;

	if (copy_from_user(&x, arg, sizeof(x)))
		return -EFAULT;
	src = fget(x.fd);
	if (!src)
		return -EBADF;
	from = src->private_data;
	if (src->f_op != &fops || from == s) {
		fput(src);
		return -EINVAL;
	}
	mutex_lock(&from->lock);
	list_for_each_entry_safe_reverse(r, tmp, &from->res, link)
		if (r->release == queue_release)
			rc = -EBUSY;
		else if (r->release == vram_release) {
			struct vram *v = container_of(r, struct vram, r);

			n += v->pt->entries;
			if (pci_of(v->peer) != x.pci)
				rc = -EINVAL;
			list_move_tail(&r->link, &moved);
		}
	if (!rc && n * VRAM_PAGE != x.len)
		rc = -EINVAL;
	list_for_each_entry(r, &moved, link) {
		struct vram *v = container_of(r, struct vram, r);

		for (i = 0; !rc && i < v->pt->entries; i++, k++)
			if (put_user(vram_addr(v, i), (u64 __user *)x.out + k))
				rc = -EFAULT;
	}
	if (rc)
		list_splice(&moved, &from->res);  // nothing moves
	mutex_unlock(&from->lock);
	fput(src);
	if (rc)
		return rc;
	mutex_lock(&s->lock);
	list_splice(&moved, &s->res);
	mutex_unlock(&s->lock);
	return 0;
}

static long xmem_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	void __user *p = (void __user *)arg;

	switch (cmd) {
	case XMEM_PIN: return xmem_pin(f->private_data, p);
	case XMEM_HOST: return xmem_host(f->private_data, p);
	case XMEM_QUEUE: return xmem_queue(f->private_data, p);
	case XMEM_RW: return xmem_rw(f->private_data, p);
	case XMEM_ADOPT: return xmem_adopt(f->private_data, p);
	}
	return -ENOTTY;
}

static const struct file_operations fops = {
	.owner = THIS_MODULE, .open = xmem_open, .release = xmem_release, .unlocked_ioctl = xmem_ioctl,
};
static struct miscdevice dev = { .minor = MISC_DYNAMIC_MINOR, .name = "xmem", .fops = &fops, .mode = 0600 };
module_misc_device(dev);
