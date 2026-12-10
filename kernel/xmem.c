// xmem: lets a GPU drive NVMe I/O queues that Linux reserved for it (0001 patch), with data
// landing in VRAM. Per open file it pins VRAM exported as a POSIX fd (0002 patch) and host
// pages, returns their bus addresses, and creates queue pairs whose rings lie in that pinned
// memory. Addresses are mapped for the device named in the request (the SSD; with the IOMMU on these are
// IOVAs), or physical when none is named. Closing the file deletes the queues before unpinning anything.
// XMEM_ADOPT moves another file's VRAM pins into this one (a server taking over a client's pins: the addresses come
// from the kernel, and the pins and the queues that use them share one file).
// /dev/xmem is root-only; it also makes claims, one node /dev/xmem-<uid> each (handed to one tenant), whose files pin
// only for the claim's drive and within its byte budgets, make queues only on its queue ids and map only its doorbell
// pages. A claim holds a module reference until it is destroyed. Queue ids whose doorbells share a block with Linux's
// are refused for every file (claim.h, doorbell.h).
// XMEM_RW is a single MMIO access used by tests to stand in for a peer device.
#include <linux/atomic.h>
#include <linux/dma-mapping.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/refcount.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/uaccess.h>
#include <linux/xarray.h>
#include "claim.h"
#include "nv-p2p.h"

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("NVMe queues driven by a GPU, with data in VRAM");

int nvme_pci_peer_queue(struct pci_dev *pdev, u16 qid, u16 depth, dma_addr_t sq, dma_addr_t cq);
int nvme_pci_linux_queues(struct pci_dev *pdev);

// pci: domain << 16 | bus << 8 | devfn of the device that will DMA (0: physical addresses)
struct xmem_pin { __s32 fd; __u32 entries; __u64 len, out; __u32 pci, pad; __u64 va; };  // out: len / 64 KiB addresses
struct xmem_host { __u64 va, len, out; __u32 pci, pad; };                     // out: len / 4 KiB addresses
struct xmem_queue { __u32 pci; __u16 qid, depth; __u64 sq, cq; };  // pci: the controller
struct xmem_rw { __u64 pa, val; __u32 write; };
// fd: another /dev/xmem file; out: len / 64 KiB addresses; uid: returns the claim of that file ("": none); adopt_id: unique id for XMEM_UNPIN_VRAM
struct xmem_adopt { __s32 fd; __u32 pci; __u64 len, out; char uid[64]; __u64 adopt_id; };
// Claim uid: pins only for drive pci, queues only on ids [qid0, qid0 + nq) (nq 0: none, and no doorbells), at most vram
// and host bytes pinned. Listing fills stride (doorbell bytes), stuck (a queue of the drive could not be deleted) and
// the bytes used.
struct xmem_claim { char uid[64]; __u32 pci, stride; __u16 qid0, nq; __u32 stuck; __u64 vram, host, vram_used, host_used; };
struct xmem_claims { __u32 n, pad; __u64 out; };  // room for n claims at out; n returns how many there are
#define XMEM_PIN _IOWR('x', 1, struct xmem_pin)
#define XMEM_RW _IOWR('x', 2, struct xmem_rw)
#define XMEM_HOST _IOW('x', 3, struct xmem_host)
#define XMEM_QUEUE _IOW('x', 4, struct xmem_queue)
#define XMEM_ADOPT _IOWR('x', 5, struct xmem_adopt)
#define XMEM_CLAIM_CREATE _IOW('x', 6, struct xmem_claim)
#define XMEM_CLAIM_DESTROY _IOW('x', 7, char[64])          // the uid
#define XMEM_CLAIM_LIST _IOWR('x', 8, struct xmem_claims)  // a claim's node lists only its claim
#define XMEM_UNPIN_VRAM _IOW('x', 9, __u64)                // unpin all VRAM extents from one XMEM_ADOPT by adopt_id (after DMA drain)
#define VRAM_PAGE (64 << 10)

enum { VRAM_BYTES, HOST_BYTES };
struct claim {
	struct list_head link;
	struct miscdevice misc;
	refcount_t files;  // 1 + open files of the node; opens count only while it is listed (under claims_lock)
	struct pci_dev *drive;
	u32 pci, stride;
	u16 qid0, nq;
	u64 max[2], used[2];  // used: under claims_lock, and back to 0 only when every pin it pays for is unpinned
	char uid[64], name[sizeof("xmem-") + 64];
};
struct res { struct list_head link; void (*release)(struct res *); };  // released newest first
struct vram { struct res r; struct nvidia_p2p_page_table *pt; struct pci_dev *peer; struct nvidia_p2p_dma_mapping *map; u64 va, len, adopt_id; struct claim *claim; };
struct host { struct res r; unsigned long n; struct pci_dev *peer; struct claim *claim; dma_addr_t *dma; struct page *pages[]; };
struct queue { struct res r; struct pci_dev *pdev; u16 qid, depth; u64 sq, cq; };
struct file_state { struct mutex lock; struct list_head res; struct claim *claim; };  // claim: NULL for /dev/xmem
static atomic64_t next_adopt_id = ATOMIC64_INIT(0);
static LIST_HEAD(claims);
static DEFINE_MUTEX(claims_lock);  // never held while taking misc_mtx (open may run under it)
static DEFINE_MUTEX(create_lock);  // one create or destroy at a time: the list does not change between check and add
static DEFINE_XARRAY(stuck);  // drives (pci ids) with a queue that could not be deleted: they may still DMA
static const struct file_operations fops;
static struct miscdevice dev;

static struct pci_dev *peer_of(u32 pci)
{
	return pci_get_domain_bus_and_slot(pci >> 16, pci >> 8 & 0xff, pci & 0xff);
}

static u32 pci_of(struct pci_dev *d)
{
	return d ? (u32)pci_domain_nr(d->bus) << 16 | d->bus->number << 8 | d->devfn : 0;
}

// Pins for a stuck drive are never unpinned; physical addresses (no peer) may be any drive's.
static bool stuck_for(struct pci_dev *peer)
{
	return peer ? xa_load(&stuck, pci_of(peer)) != NULL : !xa_empty(&stuck);
}

// Takes len bytes of budget k of claim c (none for a /dev/xmem file); unpinning gives them back.
static int charge(struct claim *c, int k, u64 len)
{
	int rc = -EDQUOT;

	if (!c)
		return 0;
	mutex_lock(&claims_lock);
	if (claim_fits(c->used[k], c->max[k], len)) {
		c->used[k] += len;
		rc = 0;
	}
	mutex_unlock(&claims_lock);
	return rc;
}

static void uncharge(struct claim *c, int k, u64 len)
{
	if (!c)
		return;
	mutex_lock(&claims_lock);
	c->used[k] -= len;
	mutex_unlock(&claims_lock);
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
	uncharge(v->claim, VRAM_BYTES, v->len);
}

static void vram_release(struct res *r)
{
	struct vram *v = container_of(r, struct vram, r);

	if (!stuck_for(v->peer))  // else it stays charged too: the claim cannot be destroyed until reboot
		vram_unpin(v);
}

static void host_unpin(struct host *h)
{
	unsigned long i;

	for (i = 0; h->dma && i < h->n && h->dma[i]; i++)  // 0: not mapped (a mapping failed there)
		dma_unmap_page(&h->peer->dev, h->dma[i], PAGE_SIZE, DMA_BIDIRECTIONAL);
	kvfree(h->dma);
	pci_dev_put(h->peer);
	unpin_user_pages(h->pages, h->n);
	uncharge(h->claim, HOST_BYTES, (u64)h->n << PAGE_SHIFT);
}

static void host_release(struct res *r)
{
	struct host *h = container_of(r, struct host, r);

	if (!stuck_for(h->peer))
		host_unpin(h);
}

static void queue_release(struct res *r)
{
	struct queue *q = container_of(r, struct queue, r);

	if (nvme_pci_peer_queue(q->pdev, q->qid, q->depth, 0, 0)) {  // also after a reset dropped it: leak, stay safe
		if (!xa_insert(&stuck, pci_of(q->pdev), xa_mk_value(1), GFP_KERNEL | __GFP_NOFAIL))
			__module_get(THIS_MODULE);  // until reboot: an unload would forget the drive
		pr_warn("xmem: queue %u of %s not deleted; memory pinned for it is kept until reboot\n", q->qid, pci_name(q->pdev));
	}
	pci_dev_put(q->pdev);
}

// 0 if queue ids [qid0, qid0 + nq) keep their doorbells clear of Linux's on controller d; -ERANGE if not; -ENODEV if
// the patched nvme does not drive d.
static int isolated(struct pci_dev *d, u16 qid0, u16 nq)
{
	const int n = nq ? nvme_pci_linux_queues(d) : 0;

	return n < 0 ? n : claim_qids_isolated(n, qid0, nq) ? 0 : -ERANGE;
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

static bool overlaps(u64 a, u64 alen, u64 b, u64 blen)
{
	return a < b + blen && b < a + alen;
}

static bool vram_used_by_queue(struct file_state *s, struct vram *v)
{
	struct res *r;
	u32 i;

	list_for_each_entry(r, &s->res, link) {
		if (r->release == queue_release) {
			struct queue *q = container_of(r, struct queue, r);

			if (q->pdev != v->peer)
				continue;
			for (i = 0; i < v->pt->entries; i++) {
				const u64 base = vram_addr(v, i);

				if (overlaps(q->sq, (u64)q->depth * 64, base, VRAM_PAGE) ||
				    overlaps(q->cq, (u64)q->depth * 16, base, VRAM_PAGE))
					return true;
			}
		}
	}
	return false;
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
	struct claim *c = NULL, *o;

	if (!s)
		return -ENOMEM;
	if (iminor(inode) != dev.minor) {  // a claim's node: listed claims only, so none being destroyed
		mutex_lock(&claims_lock);
		list_for_each_entry(o, &claims, link)
			if (o->misc.minor == iminor(inode)) {
				c = o;
				refcount_inc(&c->files);
			}
		mutex_unlock(&claims_lock);
		if (!c) {
			kfree(s);
			return -ENODEV;
		}
	}
	mutex_init(&s->lock);
	INIT_LIST_HEAD(&s->res);
	s->claim = c;
	f->private_data = s;
	return 0;
}

static int xmem_release(struct inode *inode, struct file *f)
{
	struct file_state *s = f->private_data;
	struct claim *c = s->claim;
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
	if (c)
		refcount_dec(&c->files);  // last: the claim may be destroyed from here on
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
	if (s->claim && x.pci != s->claim->pci)
		return -EACCES;
	v = kzalloc(sizeof(*v), GFP_KERNEL);
	if (!v)
		return -ENOMEM;
	v->claim = s->claim;
	v->len = x.len;
	rc = charge(v->claim, VRAM_BYTES, v->len);  // before the pin takes BAR1 space
	if (rc) {
		kfree(v);
		return rc;
	}
#ifdef XMEM_STOCK_P2P  // stock nvidia.ko (data-center GPUs): pin by the caller's CUDA virtual address, no 0002 patch
	v->va = x.va;
	rc = nvidia_p2p_get_pages_persistent(x.va, x.len, &v->pt, 0);
#else
	rc = nvidia_p2p_get_pages_fd(x.fd, 0, x.len, &v->pt);
#endif
	if (rc) {
		uncharge(v->claim, VRAM_BYTES, v->len);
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
	int rc;

	if (copy_from_user(&x, arg, sizeof(x)))
		return -EFAULT;
	if (!x.len || !PAGE_ALIGNED(x.va) || !PAGE_ALIGNED(x.len) || x.len >> PAGE_SHIFT > (INT_MAX - sizeof(struct host)) / sizeof(struct page *))
		return -EINVAL;  // kvzalloc stops at INT_MAX bytes; pin_user_pages_fast counts pages in an int
	if (s->claim && x.pci != s->claim->pci)
		return -EACCES;
	rc = charge(s->claim, HOST_BYTES, x.len);
	if (rc)
		return rc;
	h = kvzalloc(struct_size(h, pages, x.len >> PAGE_SHIFT), GFP_KERNEL);
	if (!h) {
		uncharge(s->claim, HOST_BYTES, x.len);
		return -ENOMEM;
	}
	h->claim = s->claim;
	h->n = x.len >> PAGE_SHIFT;
	got = pin_user_pages_fast(x.va, h->n, FOLL_WRITE | FOLL_LONGTERM, h->pages);
	if (got != h->n) {
		if (got > 0)
			unpin_user_pages(h->pages, got);
		kvfree(h);
		uncharge(s->claim, HOST_BYTES, x.len);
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
			rc = h->peer ? -ENOMEM : -ENODEV;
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
	if (s->claim && (x.pci != s->claim->pci || !claim_has_qid(s->claim->qid0, s->claim->nq, x.qid)))
		return -EACCES;
	if ((x.sq | x.cq) & (SZ_4K - 1))  // NVMe: queue bases are page-aligned
		return -EINVAL;
	q = kzalloc(sizeof(*q), GFP_KERNEL);
	if (!q)
		return -ENOMEM;
	q->pdev = peer_of(x.pci);
	q->qid = x.qid;
	q->depth = x.depth;
	q->sq = x.sq;
	q->cq = x.cq;
	mutex_lock(&s->lock);  // held until the queue is on the list: XMEM_ADOPT cannot move its pins away meanwhile
	ok = q->pdev && pinned(s, x.sq, (u64)x.depth * 64, q->pdev) && pinned(s, x.cq, (u64)x.depth * 16, q->pdev);
	rc = !q->pdev ? -ENODEV : !ok ? -EINVAL : q->pdev->class != PCI_CLASS_STORAGE_EXPRESS ? -ENODEV
	     : isolated(q->pdev, x.qid, 1) ?: nvme_pci_peer_queue(q->pdev, x.qid, x.depth, x.sq, x.cq);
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

// The VRAM pins of file x.fd, mapped for device x.pci and len bytes in all, move to this file; out gets their addresses
// in the order they were pinned, uid the claim of that file (whose budget they stay charged to). Host pages stay; a
// file with queues is refused (they may use the pins).
static long xmem_adopt(struct file_state *s, struct xmem_adopt __user *arg)
{
	struct xmem_adopt x;
	struct file *src;
	struct file_state *from;
	struct res *r, *tmp;
	LIST_HEAD(moved);
	u64 n = 0, k = 0, id = 0;
	u32 i;
	long rc = 0;

	if (copy_from_user(&x, arg, sizeof(x)))
		return -EFAULT;
	if (!x.len || x.len % VRAM_PAGE)
		return -EINVAL;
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
	strscpy_pad(x.uid, from->claim ? from->claim->uid : "", sizeof(x.uid));
	if (!rc && copy_to_user(arg->uid, x.uid, sizeof(x.uid)))
		rc = -EFAULT;
	if (!rc) {
		id = atomic64_inc_return(&next_adopt_id);
		if (put_user(id, &arg->adopt_id))
			rc = -EFAULT;
	}
	if (rc) {
		list_splice(&moved, &from->res);  // nothing moves
	} else {
		list_for_each_entry(r, &moved, link)
			container_of(r, struct vram, r)->adopt_id = id;
	}
	mutex_unlock(&from->lock);
	fput(src);
	if (rc)
		return rc;
	mutex_lock(&s->lock);
	list_splice(&moved, &s->res);
	mutex_unlock(&s->lock);
	return 0;
}

// Dynamically unpins all VRAM extents moved by one XMEM_ADOPT (identified by its adopt_id) once the caller has drained
// all in-flight DMAs targeting them. Refused with -EIO if a peer drive is stuck (pins stay until reboot) or -EBUSY if
// an active queue overlaps any page.
static long xmem_unpin_vram(struct file_state *s, const __u64 __user *arg)
{
	__u64 id;
	struct res *r, *tmp;
	LIST_HEAD(dead);
	bool found = false;
	long rc = 0;

	if (copy_from_user(&id, arg, sizeof(id)))
		return -EFAULT;
	if (!id)
		return -EINVAL;
	mutex_lock(&s->lock);
	list_for_each_entry(r, &s->res, link) {
		if (r->release == vram_release) {
			struct vram *v = container_of(r, struct vram, r);

			if (v->adopt_id == id) {
				found = true;
				if (stuck_for(v->peer)) {
					rc = -EIO;
					break;
				}
				if (vram_used_by_queue(s, v)) {
					rc = -EBUSY;
					break;
				}
			}
		}
	}
	if (!found)
		rc = -ENOENT;
	if (!rc) {
		list_for_each_entry_safe(r, tmp, &s->res, link) {
			if (r->release == vram_release && container_of(r, struct vram, r)->adopt_id == id)
				list_move_tail(&r->link, &dead);
		}
	}
	mutex_unlock(&s->lock);
	list_for_each_entry_safe(r, tmp, &dead, link) {
		struct vram *v = container_of(r, struct vram, r);

		list_del(&r->link);
		vram_unpin(v);
		kfree(v);
	}
	return rc;
}

// The doorbell stride of NVMe controller d (CAP.DSTRD); 0 if its registers cannot be read.
static u32 db_stride(struct pci_dev *d)
{
	void __iomem *regs = pci_iomap(d, 0, 8);
	u64 cap;

	if (!regs)
		return 0;
	cap = readq(regs);
	pci_iounmap(d, regs);
	return cap == ~0ULL ? 0 : 4u << (cap >> 32 & 0xf);
}

static long claim_create(struct xmem_claim __user *arg)
{
	struct xmem_claim x;
	struct claim *c, *o;
	long rc = 0;

	if (copy_from_user(&x, arg, sizeof(x)))
		return -EFAULT;
	if (!claim_uid_ok(x.uid, sizeof(x.uid)) || !claim_qids_ok(x.qid0, x.nq))
		return -EINVAL;
	c = kzalloc(sizeof(*c), GFP_KERNEL);
	if (!c)
		return -ENOMEM;
	c->drive = peer_of(x.pci);
	c->stride = c->drive && c->drive->class == PCI_CLASS_STORAGE_EXPRESS ? db_stride(c->drive) : 0;
	if (!c->stride) {
		pci_dev_put(c->drive);
		kfree(c);
		return -ENODEV;
	}
	rc = isolated(c->drive, x.qid0, x.nq);
	refcount_set(&c->files, 1);
	c->pci = x.pci;
	c->qid0 = x.qid0;
	c->nq = x.nq;
	c->max[VRAM_BYTES] = x.vram;
	c->max[HOST_BYTES] = x.host;
	strscpy(c->uid, x.uid, sizeof(c->uid));
	snprintf(c->name, sizeof(c->name), "xmem-%s", c->uid);
	c->misc = (struct miscdevice){ .minor = MISC_DYNAMIC_MINOR, .name = c->name, .fops = &fops, .mode = 0600 };
	mutex_lock(&create_lock);
	mutex_lock(&claims_lock);
	if (xa_load(&stuck, c->pci))
		rc = -EIO;
	list_for_each_entry(o, &claims, link)
		if (!strcmp(o->uid, c->uid))
			rc = -EEXIST;
		else if (!rc && o->pci == c->pci && claim_qids_overlap(o->qid0, o->nq, c->qid0, c->nq))
			rc = -EBUSY;
	mutex_unlock(&claims_lock);
	if (!rc)
		rc = misc_register(&c->misc);
	if (!rc) {
		mutex_lock(&claims_lock);
		list_add_tail(&c->link, &claims);  // from here on its node opens
		mutex_unlock(&claims_lock);
		__module_get(THIS_MODULE);  // rmmod is refused while the claim exists
	}
	mutex_unlock(&create_lock);
	if (rc) {
		pci_dev_put(c->drive);
		kfree(c);
	}
	return rc;
}

// Refused while a file of the claim is open or a pin it pays for remains, also one another file adopted.
static long claim_destroy(const char __user *arg)
{
	char uid[64];
	struct claim *c, *found = NULL;
	long rc = -ENOENT;

	if (copy_from_user(uid, arg, sizeof(uid)))
		return -EFAULT;
	mutex_lock(&create_lock);
	mutex_lock(&claims_lock);
	list_for_each_entry(c, &claims, link)
		if (!strncmp(c->uid, uid, sizeof(uid))) {
			found = c;
			break;
		}
	if (found)
		rc = found->used[VRAM_BYTES] || found->used[HOST_BYTES] || !refcount_dec_if_one(&found->files) ? -EBUSY : 0;
	if (!rc)
		list_del(&found->link);  // no open finds it from here on
	mutex_unlock(&claims_lock);
	if (!rc)
		misc_deregister(&found->misc);
	mutex_unlock(&create_lock);
	if (rc)
		return rc;
	pci_dev_put(found->drive);
	kfree(found);
	module_put(THIS_MODULE);
	return 0;
}

static void describe(const struct claim *c, struct xmem_claim *e)
{
	memset(e, 0, sizeof(*e));
	memcpy(e->uid, c->uid, sizeof(e->uid));
	e->pci = c->pci;
	e->stride = c->stride;
	e->qid0 = c->qid0;
	e->nq = c->nq;
	e->stuck = xa_load(&stuck, c->pci) != NULL;
	e->vram = c->max[VRAM_BYTES];
	e->host = c->max[HOST_BYTES];
	e->vram_used = c->used[VRAM_BYTES];
	e->host_used = c->used[HOST_BYTES];
}

// Snapshot under claims_lock, copied out after it: a caller's memory may stall the copy.
static long claim_list(struct file_state *s, struct xmem_claims __user *arg)
{
	struct xmem_claims x;
	struct xmem_claim *e = NULL;
	struct claim *c;
	u32 n = 0, k = 0;
	long rc = 0;

	if (copy_from_user(&x, arg, sizeof(x)))
		return -EFAULT;
	mutex_lock(&claims_lock);
	list_for_each_entry(c, &claims, link)
		n += !s->claim || c == s->claim;  // a claim's node sees its own only
	if (min(x.n, n)) {
		e = kvcalloc(min(x.n, n), sizeof(*e), GFP_KERNEL);
		list_for_each_entry(c, &claims, link)
			if (e && k < x.n && (!s->claim || c == s->claim))
				describe(c, &e[k++]);
		rc = e ? 0 : -ENOMEM;
	}
	mutex_unlock(&claims_lock);
	if (!rc && k && copy_to_user((struct xmem_claim __user *)x.out, e, (size_t)k * sizeof(*e)))
		rc = -EFAULT;
	kvfree(e);
	return rc ?: put_user(n, &arg->n);
}

// A claim's file maps the BAR0 pages holding its queues' doorbells; offsets are BAR0's, as in sysfs resource0.
static int xmem_mmap(struct file *f, struct vm_area_struct *vma)
{
	struct claim *c = ((struct file_state *)f->private_data)->claim;
	const u64 len = vma->vm_end - vma->vm_start;
	u64 at;

	if (!c)
		return -ENODEV;
	if (!(vma->vm_flags & VM_SHARED))  // a private copy of registers means nothing
		return -EINVAL;
	if (!claim_db_ok(c->qid0, c->nq, c->stride, vma->vm_pgoff, vma_pages(vma), PAGE_SIZE))
		return -EACCES;
	at = (u64)vma->vm_pgoff << PAGE_SHIFT;
	if (at + len > pci_resource_len(c->drive, 0))
		return -EINVAL;
	vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
	return io_remap_pfn_range(vma, vma->vm_start, (pci_resource_start(c->drive, 0) + at) >> PAGE_SHIFT, len,
				  vma->vm_page_prot);
}

static long xmem_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	struct file_state *s = f->private_data;
	void __user *p = (void __user *)arg;

	switch (cmd) {
	case XMEM_PIN: return xmem_pin(s, p);
	case XMEM_HOST: return xmem_host(s, p);
	case XMEM_QUEUE: return xmem_queue(s, p);
	case XMEM_CLAIM_LIST: return claim_list(s, p);
	}
	if (s->claim)  // a claim's node: none of the calls below
		return -ENOTTY;
	switch (cmd) {
	case XMEM_RW: return xmem_rw(s, p);
	case XMEM_ADOPT: return xmem_adopt(s, p);
	case XMEM_UNPIN_VRAM: return xmem_unpin_vram(s, p);
	case XMEM_CLAIM_CREATE: return claim_create(p);
	case XMEM_CLAIM_DESTROY: return claim_destroy(p);
	}
	return -ENOTTY;
}

static const struct file_operations fops = {
	.owner = THIS_MODULE, .open = xmem_open, .release = xmem_release, .unlocked_ioctl = xmem_ioctl, .mmap = xmem_mmap,
};
static struct miscdevice dev = { .minor = MISC_DYNAMIC_MINOR, .name = "xmem", .fops = &fops, .mode = 0600 };
module_misc_device(dev);
