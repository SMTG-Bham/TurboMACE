// Optional native PLUMED context (#852): one walker's kernel driven from C++, so a step's command sequence
// (positions, masses, box, forces, virial, prepareCalc, isEnergyNeeded, performCalcNoUpdate, getBias) costs one
// Python call instead of about a dozen. Built only with -DTURBOMACE_PLUMED_ROOT=<PLUMED prefix>; PLUMED's public
// wrapper (libplumedWrapper.a) loads the user's kernel at runtime, so there is no link dependency on the kernel.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <plumed/wrapper/Plumed.h>

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {
using Vec = nb::ndarray<nb::numpy, const double, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using Coords = nb::ndarray<nb::numpy, const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Mat = nb::ndarray<nb::numpy, const double, nb::shape<3, 3>, nb::c_contig, nb::device::cpu>;
using OutCoords = nb::ndarray<nb::numpy, double, nb::shape<-1, 3>>;
using OutMat = nb::ndarray<nb::numpy, double, nb::shape<3, 3>>;

constexpr double kEvKjmol = 96.48530749925792;  // kJ/mol per eV, as PLUMED's UNITS ENERGY=eV (PLUMED_EV_KJMOL)

class Context {
    // Every buffer handed to cmd keeps its address for the context's lifetime (PLUMED keeps the pointers).
    size_t n_;
    std::vector<double> masses_, positions_, forces_, charges_;
    std::array<double, 9> box_{}, virial_{};
    bool periodic_;
    double bias_ = 0.0, energy_ = 0.0;
    int need_ = 0, stop_ = 0;
    PLMD::Plumed kernel_;
    bool closed_ = false;

  public:
    Context(const std::string &kernel_path, Vec masses, std::optional<Mat> cell, double kt, double timestep_fs,
            const std::string &input, const std::string &log, bool restart, std::optional<Vec> charges)
        : n_(masses.shape(0)), masses_(masses.data(), masses.data() + masses.shape(0)), positions_(3 * n_),
          forces_(3 * n_), periodic_(cell.has_value()),
          kernel_(kernel_path.empty() ? PLMD::Plumed() : PLMD::Plumed::dlopen(kernel_path.c_str())) {
        if (!kernel_.valid()) throw std::runtime_error("cannot load the PLUMED kernel " + kernel_path);
        if (cell) std::copy_n(cell->data(), 9, box_.data());
        if (charges) {
            if (charges->shape(0) != n_) throw std::invalid_argument("one PLUMED charge per atom is needed");
            charges_.assign(charges->data(), charges->data() + n_);
        }
        int api = 0;
        kernel_.cmd("getApiVersion", &api);
        if (api < 4) throw std::runtime_error("PLUMED API " + std::to_string(api) + " is too old (4 or later is needed)");
        kernel_.cmd("setMDEngine", "turbomace");
        kernel_.cmd("setMDLengthUnits", 0.1);
        kernel_.cmd("setMDEnergyUnits", kEvKjmol);
        kernel_.cmd("setMDTimeUnits", 0.001);
        kernel_.cmd("setMDMassUnits", 1.0);
        if (!charges_.empty()) kernel_.cmd("setMDChargeUnits", 1.0);
        kernel_.cmd("setNatoms", int(n_));
        kernel_.cmd("setTimestep", timestep_fs);
        kernel_.cmd("setKbT", kt);
        kernel_.cmd("setRestart", int(restart));
        kernel_.cmd("setLogFile", log.c_str());
        kernel_.cmd("setPlumedDat", input.c_str());
        kernel_.cmd("init");
        kernel_.cmd("setStopFlag", &stop_);  // raised by update when an action asks to stop (COMMITTOR, #850)
    }

    // The bias at ``positions`` with the box in ``cell``; true when PLUMED needs the model's energy first (then
    // call ``finish``). ``checkpoint`` asks PLUMED to flush its files at this step's update.
    bool calc(long long step, Coords positions, bool checkpoint) {
        if (positions.shape(0) != n_) throw std::invalid_argument("wrong number of PLUMED positions");
        std::copy_n(positions.data(), 3 * n_, positions_.data());
        std::fill(forces_.begin(), forces_.end(), 0.0);
        virial_.fill(0.0);
        long s = long(step);
        kernel_.cmd("setStepLong", &s);
        kernel_.cmd("setPositions", positions_.data());
        kernel_.cmd("setMasses", masses_.data());
        if (!charges_.empty()) kernel_.cmd("setCharges", charges_.data());
        if (periodic_) kernel_.cmd("setBox", box_.data());
        kernel_.cmd("setForces", forces_.data());
        kernel_.cmd("setVirial", virial_.data());
        if (checkpoint) kernel_.cmd("doCheckPoint", 1);
        kernel_.cmd("prepareCalc");
        need_ = 0;
        kernel_.cmd("isEnergyNeeded", &need_);
        if (need_) return true;
        kernel_.cmd("performCalcNoUpdate");
        kernel_.cmd("getBias", &bias_);
        return false;
    }

    // After ``calc`` returned true: the model's energy, forces and (optional) dE/dstrain. The forces and virial
    // buffers then hold the bias's own part (PLUMED returns 1 + dB/dE times the model's).
    void finish(double energy, Coords forces, std::optional<Mat> virial) {
        if (forces.shape(0) != n_) throw std::invalid_argument("wrong number of model forces");
        std::copy_n(forces.data(), 3 * n_, forces_.data());
        if (virial) std::copy_n(virial->data(), 9, virial_.data());
        energy_ = energy;
        kernel_.cmd("setEnergy", &energy_);
        kernel_.cmd("performCalcNoUpdate");
        kernel_.cmd("getBias", &bias_);
        for (size_t j = 0; j < 3 * n_; ++j) forces_[j] -= forces.data()[j];
        if (virial)
            for (int j = 0; j < 9; ++j) virial_[j] -= virial->data()[j];
    }

    // PLUMED's update; true when an action asked the MD code to stop (latched, as PLUMED sets the flag only).
    bool update() {
        kernel_.cmd("update");
        return stop_ != 0;
    }
    void read_input_line(const std::string &line) { kernel_.cmd("readInputLine", line.c_str()); }

    void close() {
        if (!closed_) {
            kernel_ = PLMD::Plumed();  // drops the reference: the kernel finalises (files flushed and closed)
            closed_ = true;
        }
    }

    double bias() const { return bias_; }
    size_t natoms() const { return n_; }
    double *forces() { return forces_.data(); }
    double *virial() { return virial_.data(); }
    double *box() { return box_.data(); }
    bool periodic() const { return periodic_; }
};
}  // namespace

NB_MODULE(_plumed_native, m) {
    m.doc() = "Optional native PLUMED context (built with TURBOMACE_PLUMED_ROOT)";
    nb::class_<Context>(m, "Context")
        .def(nb::init<const std::string &, Vec, std::optional<Mat>, double, double, const std::string &,
                      const std::string &, bool, std::optional<Vec>>(),
             "kernel_path"_a, "masses"_a, "cell"_a.none(), "kt"_a, "timestep_fs"_a, "input"_a, "log"_a,
             "restart"_a, "charges"_a.none() = nb::none())
        .def("calc", &Context::calc, "step"_a, "positions"_a, "checkpoint"_a)
        .def("finish", &Context::finish, "energy"_a, "forces"_a, "virial"_a.none())
        .def("update", &Context::update)
        .def("read_input_line", &Context::read_input_line)
        .def("close", &Context::close)
        .def_prop_ro("bias", &Context::bias)
        // Views of the context's own buffers, which keep the context alive: read forces and virial after
        // calc/finish; the caller writes the box into cell before calc (a barostat's).
        .def_prop_ro("forces", [](nb::handle self) {
            auto &c = nb::cast<Context &>(self);
            size_t shape[2] = {c.natoms(), 3};
            return OutCoords(c.forces(), 2, shape, self);
        })
        .def_prop_ro("virial", [](nb::handle self) {
            auto &c = nb::cast<Context &>(self);
            size_t shape[2] = {3, 3};
            return OutMat(c.virial(), 2, shape, self);
        })
        .def_prop_ro("cell", [](nb::handle self) -> nb::object {
            auto &c = nb::cast<Context &>(self);
            if (!c.periodic()) return nb::none();
            size_t shape[2] = {3, 3};
            return nb::cast(OutMat(c.box(), 2, shape, self));
        });
}
