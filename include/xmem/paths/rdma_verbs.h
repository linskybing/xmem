// Verbs set-up shared by path "rdma" and the region exporter (tools/rdma_export.cpp): a device port with its protection
// domain, and reliable-connected queue pairs brought up from the peer's rdma_endpoint. Needs libibverbs.
#pragma once

#include <infiniband/verbs.h>
#include <limits.h>
#include <stdlib.h>

#include <memory>
#include <stdexcept>
#include <string>

#include "xmem/paths/rdma_core.h"

namespace xmem {

// rc: the error number (verbs calls return it, or set errno and return NULL); 0: none to report
[[noreturn]] inline void rdma_fail(const std::string& what, int rc)
{
    throw std::runtime_error("xmem: rdma: " + what + (rc ? std::string(": ") + std::strerror(rc) : ""));
}

// PCI address of an RDMA device from sysfs, e.g. mlx5_0 -> 0000:d8:00.0
inline std::string rdma_pci(const std::string& dev)
{
    char real[PATH_MAX];
    if (!realpath(("/sys/class/infiniband/" + dev + "/device").c_str(), real))
        rdma_fail("no PCI device for " + dev, errno);
    return strrchr(real, '/') + 1;
}

class rdma_device {
public:
    rdma_device(const std::string& name, uint32_t port, int gid) : port_(port), gid_(gid)
    {
        int n = 0;
        ibv_device** list = ibv_get_device_list(&n);
        for (int i = 0; list && i < n && !ctx_; i++)
            if (name == ibv_get_device_name(list[i]))
                ctx_ = ibv_open_device(list[i]);
        if (list)
            ibv_free_device_list(list);
        if (!ctx_)
            rdma_fail("cannot open device " + name, errno);
        ibv_device_attr dev{};
        int rc = (pd_ = ibv_alloc_pd(ctx_)) ? 0 : errno;
        rc = rc ? rc : ibv_query_port(ctx_, port_, &attr_);
        rc = rc ? rc : ibv_query_device(ctx_, &dev);
        if (rc || attr_.state != IBV_PORT_ACTIVE || (attr_.link_layer == IBV_LINK_LAYER_ETHERNET && gid_ < 0)) {
            close();
            rdma_fail(name + " port " + std::to_string(port) + (rc ? ": set-up" : " is not active, or Ethernet without a gid index"), rc);
        }
        init_rd_ = std::min(dev.max_qp_init_rd_atom, 255), resp_rd_ = std::min(dev.max_qp_rd_atom, 255);
    }
    ~rdma_device() { close(); }
    rdma_device(const rdma_device&) = delete;
    rdma_device& operator=(const rdma_device&) = delete;

    ibv_mr* reg(void* addr, size_t len, int access) const
    {
        ibv_mr* mr = ibv_reg_mr(pd_, addr, len, access);
        if (!mr)
            rdma_fail("register " + std::to_string(len) + " bytes (GPU memory needs nvidia_peermem)", errno);
        return mr;
    }

    ibv_context* ctx() const { return ctx_; }
    ibv_pd* pd() const { return pd_; }
    uint32_t port() const { return port_; }
    int gid() const { return gid_; }
    const ibv_port_attr& attr() const { return attr_; }
    int init_rd() const { return init_rd_; }
    int resp_rd() const { return resp_rd_; }

private:
    void close()
    {
        if (pd_)
            ibv_dealloc_pd(pd_), pd_ = nullptr;
        if (ctx_)
            ibv_close_device(ctx_), ctx_ = nullptr;
    }
    ibv_context* ctx_ = nullptr;
    ibv_pd* pd_ = nullptr;
    ibv_port_attr attr_{};
    uint32_t port_;
    int gid_, init_rd_ = 0, resp_rd_ = 0;
};

// A reliable-connected queue pair and its completion queue (depth work requests); connect() brings it to RTS against
// the peer. serve: the peer reads and writes our memory (exporter); else we only initiate.
class rdma_qp {
public:
    rdma_qp(const rdma_device& d, uint32_t depth) : d_(d)
    {
        cq_ = ibv_create_cq(d.ctx(), int(depth), nullptr, nullptr, 0);
        if (!cq_)
            rdma_fail("create a completion queue", errno);
        ibv_qp_init_attr init{};
        init.send_cq = init.recv_cq = cq_;
        init.cap.max_send_wr = depth, init.cap.max_recv_wr = 1, init.cap.max_send_sge = init.cap.max_recv_sge = 1;
        init.qp_type = IBV_QPT_RC;
        qp_ = ibv_create_qp(d.pd(), &init);
        if (!qp_) {
            const int rc = errno;
            ibv_destroy_cq(cq_);
            rdma_fail("create a queue pair", rc);
        }
    }
    ~rdma_qp()
    {
        ibv_destroy_qp(qp_);
        ibv_destroy_cq(cq_);
    }
    rdma_qp(const rdma_qp&) = delete;
    rdma_qp& operator=(const rdma_qp&) = delete;

    rdma_endpoint local() const
    {
        rdma_endpoint e;
        e.qpn = qp_->qp_num, e.psn = qp_->qp_num & 0xffffff, e.lid = d_.attr().lid, e.mtu = d_.attr().active_mtu;
        e.rd_atom = uint8_t(d_.resp_rd());
        ibv_gid g{};
        if (d_.gid() >= 0)
            if (int rc = ibv_query_gid(d_.ctx(), d_.port(), d_.gid(), &g))
                rdma_fail("query gid " + std::to_string(d_.gid()), rc);
        std::memcpy(e.gid, g.raw, 16);
        return e;
    }

    void connect(const rdma_endpoint& peer, bool serve)
    {
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_INIT, a.pkey_index = 0, a.port_num = d_.port();
        a.qp_access_flags = serve ? IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE : 0;
        if (int rc = ibv_modify_qp(qp_, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
            rdma_fail("queue pair to INIT", rc);
        a = {};
        a.qp_state = IBV_QPS_RTR;
        a.path_mtu = ibv_mtu(std::min<int>(d_.attr().active_mtu, peer.mtu));
        a.dest_qp_num = peer.qpn, a.rq_psn = peer.psn;
        a.max_dest_rd_atomic = uint8_t(d_.resp_rd()), a.min_rnr_timer = 12;
        a.ah_attr.dlid = peer.lid, a.ah_attr.port_num = d_.port();
        if (d_.gid() >= 0) {
            a.ah_attr.is_global = 1, a.ah_attr.grh.sgid_index = d_.gid(), a.ah_attr.grh.hop_limit = 64;
            std::memcpy(a.ah_attr.grh.dgid.raw, peer.gid, 16);
        }
        if (int rc = ibv_modify_qp(qp_, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                      IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
            rdma_fail("queue pair to RTR", rc);
        a = {};
        a.qp_state = IBV_QPS_RTS, a.timeout = 14, a.retry_cnt = 7, a.rnr_retry = 7, a.sq_psn = local().psn;
        a.max_rd_atomic = uint8_t(std::max(1, std::min<int>(d_.init_rd(), peer.rd_atom)));  // what the peer serves
        if (int rc = ibv_modify_qp(qp_, &a, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                      IBV_QP_MAX_QP_RD_ATOMIC))
            rdma_fail("queue pair to RTS", rc);
    }

    ibv_qp* qp() const { return qp_; }
    ibv_cq* cq() const { return cq_; }

private:
    const rdma_device& d_;
    ibv_cq* cq_ = nullptr;
    ibv_qp* qp_ = nullptr;
};

}  // namespace xmem
