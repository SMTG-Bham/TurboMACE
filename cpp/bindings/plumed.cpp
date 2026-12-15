// Optional PLUMED runtime adapter. The public wrapper owns kernel loading,
// exception translation and reference-counted finalisation.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>
#include <plumed/wrapper/Plumed.h>

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {
template <typename T, int... Sizes>
using Array = nb::ndarray<nb::numpy, T, nb::shape<Sizes...>, nb::c_contig, nb::device::cpu>;
using Input = Array<const double, -1>;
using Coordinates = Array<const double, -1, 3>;
using Cells = Array<const double, -1, 3, 3>;
using Energies = Array<double, -1>;
using Forces = Array<double, -1, 3>;
using Strains = Array<double, -1, 3, 3>;

struct Context {
    // All data handed to cmd stays at a stable address through update and finalisation.
    std::string label;
    size_t offset, n;
    bool periodic, flush;
    std::vector<double> masses, positions, forces, charges;
    std::array<double, 9> box{}, strain{};
    int stop = 0, api = 0, need = 0;
    double bias = 0, potential = 0;
    PLMD::Plumed kernel;

    Context(const std::string &path, const std::string &label, size_t offset, Input m, bool periodic, bool flush)
        : label(label), offset(offset), n(m.shape(0)), periodic(periodic), flush(flush),
          masses(m.data(), m.data() + n), positions(3*n), forces(3*n), kernel(PLMD::Plumed::dlopen(path.c_str())) {
        if (!kernel.valid()) throw std::runtime_error("Cannot load PLUMED kernel " + path);
    }

    void init(const std::string &dat, const std::string &log, double kt, double dt, bool restart,
              bool replicas, int intra, int inter) {
        kernel.cmd("getApiVersion", &api);
        if (api < 4) throw std::runtime_error("PLUMED API 4 or later required");
        kernel.cmd("setMDEngine", "turbomace");
        if (replicas) {
            kernel.cmd("GREX setMPIFIntercomm", &inter);
            kernel.cmd("GREX setMPIFIntracomm", &intra);
            kernel.cmd("GREX init");
            kernel.cmd("setMPIFComm", &intra);
        }
        kernel.cmd("setMDLengthUnits", 0.1);
        kernel.cmd("setMDEnergyUnits", 96.48530749925792);
        kernel.cmd("setMDTimeUnits", 0.001);
        kernel.cmd("setMDMassUnits", 1.0);
        kernel.cmd("setMDChargeUnits", 1.0);
        kernel.cmd("setNatoms", int(n));
        kernel.cmd("setTimestep", dt);
        kernel.cmd("setKbT", kt);
        kernel.cmd("setRestart", int(restart));
        kernel.cmd("setLogFile", log.c_str());
        kernel.cmd("setPlumedDat", dat.c_str());
        kernel.cmd("init");
        kernel.cmd("setStopFlag", &stop);
    }

    void calculate(long step, const double *x, const double *cell, bool checkpoint) {
        std::copy_n(x, 3*n, positions.data());
        std::fill(forces.begin(), forces.end(), 0.);
        strain.fill(0.);
        kernel.cmd("setStepLong", step);
        kernel.cmd("setPositions", positions.data(), {n, 3});
        kernel.cmd("setMasses", masses.data(), n);
        if (!charges.empty()) kernel.cmd("setCharges", charges.data(), n);
        if (periodic) {
            std::copy_n(cell, 9, box.data());
            kernel.cmd("setBox", box.data(), {3, 3});
        }
        kernel.cmd("setForces", forces.data(), {n, 3});
        kernel.cmd("setVirial", strain.data(), {3, 3});
        if (checkpoint || flush) kernel.cmd("doCheckPoint", 1);
        kernel.cmd("prepareCalc");
        need = 0;
        kernel.cmd("isEnergyNeeded", &need);
        if (!need) perform();
    }

    void perform() {
        kernel.cmd("performCalcNoUpdate");
        kernel.cmd("getBias", &bias);
    }
};

class Batch {
    std::string path;
    int threads;
    std::mutex busy;
    bool replicas = false;
    int intra = 0, inter = 0;
    size_t atoms = 0;
    std::vector<std::unique_ptr<Context>> walkers;
    std::vector<std::exception_ptr> failed;

    auto guard() {
        std::unique_lock lock(busy, std::try_to_lock);
        if (!lock) throw std::runtime_error("Concurrent calls on one PLUMED batch");
        return lock;
    }

    template <typename Fn> void each(Fn fn) {
        const int count = int(walkers.size());
        auto invoke = [&](int i) {
            try {
                fn(*walkers[i], i);
            } catch (const std::exception &e) {
                throw std::runtime_error(walkers[i]->label + e.what());
            }
        };
        if (count < 2 || threads == 1) {
            for (int i = 0; i < count; ++i) invoke(i);
            return;
        }
        // No exception may leave an OpenMP region. Report in walker order.
        failed.assign(count, nullptr);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(std::min(threads, count))
#endif
        for (int i = 0; i < count; ++i) {
            try { invoke(i); }
            catch (...) { failed[i] = std::current_exception(); }
        }
        for (const auto &err : failed) if (err) std::rethrow_exception(err);
    }

public:
    Batch(const std::string &path, int threads) : path(path), threads(threads) {
        if (threads < 1) throw std::invalid_argument("threads must be positive");
#ifndef _OPENMP
        if (threads > 1) throw std::invalid_argument("Parallel PLUMED batches need an OpenMP build");
#endif
    }

    int add(long long id, const std::string &dat, const std::string &log, Input m,
            bool periodic, double kt, double dt, bool restart, bool flush) {
        auto lock = guard();
        if (!m.shape(0) || m.shape(0) > std::numeric_limits<int>::max())
            throw std::invalid_argument("Invalid PLUMED atom count");
        std::string label = "PLUMED walker " + std::to_string(id) + " (" + dat + "): ";
        try {
            auto ctx = std::make_unique<Context>(path, label, atoms, m, periodic, flush);
            ctx->init(dat, log, kt, dt, restart, replicas, intra, inter);
            walkers.push_back(std::move(ctx));
            atoms += m.shape(0);
            return walkers.back()->api;
        } catch (const std::exception &e) {
            throw std::runtime_error(label + e.what());
        }
    }

    void set_replicas(int local, int roots) {
        auto lock = guard();
        if (!walkers.empty()) throw std::invalid_argument("Set communicators before setup");
        replicas = true;
        intra = local;
        inter = roots;
    }

    double exchange_delta(int partner, double current, double trial) {
        auto lock = guard();
        if (!replicas || walkers.size() != 1) throw std::invalid_argument("GREX requires one replica per rank");
        auto &k = walkers.front()->kernel;
        k.cmd("GREX savePositions");
        k.cmd("GREX setPartner", partner);
        k.cmd("GREX cacheLocalUNow", current);
        k.cmd("GREX cacheLocalUSwap", trial);
        k.cmd("GREX calculate");
        double local = 0, foreign = 0;
        k.cmd("GREX getLocalDeltaBias", &local);
        k.cmd("GREX getForeignDeltaBias", &foreign);
        return local + foreign;
    }

    void set_charges(size_t index, Input charges) {
        auto lock = guard();
        auto &ctx = *walkers.at(index);
        if (charges.shape(0) != ctx.n) throw std::invalid_argument("Wrong number of PLUMED charges");
        ctx.charges.assign(charges.data(), charges.data() + ctx.n);
    }

    bool calculate(long step, Coordinates pos, Cells cells, bool checkpoint, Energies energy, Forces force, Strains strain) {
        auto lock = guard();
        size_t n = walkers.size();
        if (pos.shape(0) != atoms || force.shape(0) != atoms || energy.shape(0) != n || strain.shape(0) != n ||
            (cells.shape(0) != n && (cells.shape(0) || std::any_of(walkers.begin(), walkers.end(),
                [](const auto &p) { return p->periodic; }))))
            throw std::invalid_argument("PLUMED batch shape does not match active walkers");
        each([&](Context &ctx, int i) {
            ctx.calculate(step, pos.data() + 3*ctx.offset, ctx.periodic ? cells.data() + 9*i : nullptr, checkpoint);
            if (ctx.need) return;
            energy.data()[i] = ctx.bias;
            std::copy_n(ctx.forces.data(), 3*ctx.n, force.data() + 3*ctx.offset);
            std::copy_n(ctx.strain.data(), 9, strain.data() + 9*i);
        });
        return std::any_of(walkers.begin(), walkers.end(), [](const auto &p) { return p->need; });
    }

    void complete(Input u, Coordinates f, Cells v, Energies energy, Forces force, Strains strain) {
        auto lock = guard();
        const auto n = walkers.size();
        if (u.shape(0) != n || f.shape(0) != atoms || v.shape(0) != n ||
            energy.shape(0) != n || force.shape(0) != atoms || strain.shape(0) != n)
            throw std::invalid_argument("Inconsistent PLUMED ENERGY arrays");
        each([&](Context &ctx, int i) {
            if (!ctx.need) return;
            ctx.potential = u.data()[i];
            const auto offset = 3*ctx.offset;
            std::copy_n(f.data() + offset, 3*ctx.n, ctx.forces.data());
            std::copy_n(v.data() + 9*i, 9, ctx.strain.data());
            ctx.kernel.cmd("setEnergy", &ctx.potential);
            ctx.perform();
            energy.data()[i] = ctx.bias;
            for (size_t j = 0; j < 3*ctx.n; ++j) force.data()[offset+j] = ctx.forces[j] - f.data()[offset+j];
            for (int j = 0; j < 9; ++j) strain.data()[9*i+j] = ctx.strain[j] - v.data()[9*i+j];
        });
    }

    bool commit() {
        auto lock = guard();
        each([](Context &ctx, int) { ctx.kernel.cmd("update"); });
        return std::any_of(walkers.begin(), walkers.end(), [](const auto &p) { return p->stop; });
    }

    void drop(const std::vector<size_t> &indices) {
        auto lock = guard();
        size_t limit = walkers.size();
        for (auto i = indices.rbegin(); i != indices.rend(); ++i) {
            if (*i >= limit) throw std::invalid_argument("Invalid PLUMED drop indices");
            limit = *i;
        }
        for (auto i = indices.rbegin(); i != indices.rend(); ++i) walkers.erase(walkers.begin() + *i);
        atoms = 0;
        for (auto &p : walkers) {
            p->offset = atoms;
            atoms += p->n;
        }
    }

    // Transfer ownership on an MD retry without reopening the walker's files.
    std::unique_ptr<Batch> pop() {
        auto lock = guard();
        if (walkers.empty()) throw std::invalid_argument("Empty PLUMED batch");
        auto out = std::make_unique<Batch>(path, threads);
        out->walkers.push_back(std::move(walkers.back()));
        walkers.pop_back();
        out->atoms = out->walkers[0]->n;
        out->walkers[0]->offset = 0;
        atoms -= out->atoms;
        return out;
    }

    void close() {
        auto lock = guard();
        walkers.clear();
        atoms = 0;
    }
};
} // namespace

NB_MODULE(_plumed_native, m) {
    using Release = nb::call_guard<nb::gil_scoped_release>;
    nb::class_<Batch>(m, "Batch")
        .def(nb::init<const std::string &, int>())
        .def("add", &Batch::add, Release())
        .def("set_replicas", &Batch::set_replicas)
        .def("exchange_delta", &Batch::exchange_delta, Release())
        .def("set_charges", &Batch::set_charges, Release())
        .def("complete", &Batch::complete, "potential"_a.noconvert(), "model_force"_a.noconvert(),
             "model_strain"_a.noconvert(), "energy"_a.noconvert(), "force"_a.noconvert(), "strain"_a.noconvert(), Release())
        .def("calculate", &Batch::calculate, "step"_a, "positions"_a.noconvert(), "cells"_a.noconvert(),
             "checkpoint"_a, "energy"_a.noconvert(), "force"_a.noconvert(), "strain"_a.noconvert(), Release())
        .def("commit", &Batch::commit, Release())
        .def("drop", &Batch::drop, Release())
        .def("pop", &Batch::pop)
        .def("close", &Batch::close, Release());
}
