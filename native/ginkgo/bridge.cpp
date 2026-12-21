#include <ginkgo/ginkgo.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <nanobind/stl/optional.h>
#include <stdexcept>
#include <string>
#include <string_view>

namespace nb = nanobind;

template<class T>
using Vector = nb::ndarray<nb::numpy, T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

class Solver
{
    using Csr = gko::matrix::Csr<double, gko::int32>;
    using Dense = gko::matrix::Dense<double>;

    std::shared_ptr<const gko::Executor> exec_;
    std::shared_ptr<const gko::LinOpFactory> factory_;
    double tolerance_;

public:
    Solver(const char* executor, int device, double tolerance, int max_iterations, const char* method,
           const char* pc, int coarse, int block, int levels, const char* cycle,
           int smoother_iters, double smoother_relax, int pgm_iterations,
           double pgm_unassigned, bool deterministic, bool skip_sorting)
        : tolerance_(tolerance)
    {
        const std::string_view name(executor);
        if (name == "reference") {
            exec_ = gko::ReferenceExecutor::create();
        } else if (name == "omp" && FEM_GINKGO_WITH_OMP) {
            exec_ = gko::OmpExecutor::create();
        } else if (name == "cuda" && device >= 0 && device < gko::CudaExecutor::get_num_devices()) {
            exec_ = gko::CudaExecutor::create(device, gko::ReferenceExecutor::create());
        } else if (name == "hip" && device >= 0 && device < gko::HipExecutor::get_num_devices()) {
            exec_ = gko::HipExecutor::create(device, gko::ReferenceExecutor::create());
        } else {
            throw std::runtime_error(std::string("Ginkgo executor or device unavailable: ") + executor);
        }

        const std::string_view preconditioner(pc);
        auto build = [&](auto params) {
            params.with_criteria(
                gko::stop::Iteration::build().with_max_iters(max_iterations),
                gko::stop::ResidualNorm<double>::build().with_reduction_factor(tolerance));
            if (preconditioner == "jacobi") {
                params.with_preconditioner(gko::preconditioner::Jacobi<double>::build()
                                               .with_max_block_size(block));
            } else if (preconditioner == "multigrid") {
                using Cycle = gko::solver::multigrid::cycle;
                const std::string_view kind(cycle);
                const auto mg_cycle = kind == "w" ? Cycle::w : kind == "f" ? Cycle::f : Cycle::v;
                auto pgm = gko::multigrid::Pgm<double>::build()
                    .with_max_iterations(pgm_iterations)
                    .with_max_unassigned_ratio(pgm_unassigned)
                    .with_deterministic(deterministic)
                    .with_skip_sorting(skip_sorting);
                params.with_preconditioner(gko::solver::Multigrid::build()
                    .with_mg_level(pgm)
                    .with_min_coarse_rows(coarse)
                    .with_max_levels(levels)
                    .with_cycle(mg_cycle)
                    .with_smoother_iters(smoother_iters)
                    .with_smoother_relax(smoother_relax)
                    .with_criteria(gko::stop::Iteration::build().with_max_iters(1u)));
            } else if (preconditioner != "none") {
                throw std::invalid_argument("Unsupported Ginkgo preconditioner");
            }
            factory_ = params.on(exec_);
        };
        const std::string_view solver(method);
        if (solver == "cg") build(gko::solver::Cg<double>::build());
        else if (solver == "gmres") build(gko::solver::Gmres<double>::build().with_krylov_dim(30u));
        else if (solver == "bicgstab") build(gko::solver::Bicgstab<double>::build());
        else throw std::invalid_argument("Unsupported Ginkgo solver");
    }

    void solve(Vector<const gko::int32> rows, Vector<const gko::int32> cols,
               Vector<const double> values, Vector<const double> rhs, Vector<double> result,
               std::optional<Vector<double>> profile) const
    {
        using Clock = std::chrono::steady_clock;
        if (profile && profile->size() != 5) {
            throw std::invalid_argument("Expected five profiling slots");
        }
        auto start = profile ? Clock::now() : Clock::time_point{};
        const auto phase = [&](size_t i) {
            if (profile) {
                exec_->synchronize();
                const auto now = Clock::now();
                (*profile)(i) = std::chrono::duration<double, std::milli>(now - start).count();
                start = now;
            }
        };
        const auto n = rhs.size();
        if (result.size() != n || rows.size() != n + 1 || cols.size() != values.size()) {
            throw std::invalid_argument("Invalid FEM CSR dimensions");
        }
        if (rows(0) != 0 || rows(n) < 0 || static_cast<size_t>(rows(n)) != values.size()
            || !std::is_sorted(rows.data(), rows.data() + rows.size())) {
            throw std::invalid_argument("Invalid FEM CSR row offsets");
        }
        for (size_t i = 0; i < cols.size(); ++i) {
            if (cols(i) < 0 || static_cast<size_t>(cols(i)) >= n) {
                throw std::invalid_argument("Invalid FEM CSR column index");
            }
        }
        if (n == 0) {
            return;
        }

        const auto host = exec_->get_master();
        const gko::dim<2> vector_size{n, 1};
        // The ndarray arguments own the buffers until this synchronous solve returns.
        auto matrix = gko::share(Csr::create_const(
            exec_, gko::dim<2>{n, n},
            gko::make_const_array_view(host, values.size(), values.data()),
            gko::make_const_array_view(host, cols.size(), cols.data()),
            gko::make_const_array_view(host, rows.size(), rows.data())));
        auto b = Dense::create_const(exec_, vector_size,
                                     gko::make_const_array_view(host, n, rhs.data()), 1);
        auto x = host == exec_
            ? Dense::create(exec_, vector_size, gko::make_array_view(host, n, result.data()), 1)
            : Dense::create(exec_, vector_size);
        x->fill(0.0);
        auto norm = Dense::create(host, gko::dim<2>{1, 1});
        b->compute_norm2(norm.get());
        const auto rhs_norm = norm->at(0, 0);
        if (!std::isfinite(rhs_norm)) {
            throw std::runtime_error("Ginkgo FEM right-hand side has a non-finite norm");
        }
        phase(0);
        auto solver = rhs_norm == 0.0 ? nullptr : factory_->generate(matrix);
        auto convergence = profile && solver
            ? gko::share(gko::log::Convergence<double>::create())
            : nullptr;
        if (convergence) {
            solver->add_logger(convergence);
        }
        phase(1);
        if (solver) {
            solver->apply(b.get(), x.get());
        }
        phase(2);
        if (profile) {
            (*profile)(4) = convergence ? convergence->get_num_iterations() : 0;
        }
        if (solver) {
            auto residual = Dense::create(exec_, vector_size);
            residual->copy_from(b.get());
            auto minus_one = gko::initialize<Dense>({-1.0}, exec_);
            auto one = gko::initialize<Dense>({1.0}, exec_);
            matrix->apply(minus_one.get(), x.get(), one.get(), residual.get());
            residual->compute_norm2(norm.get());
            if (!std::isfinite(norm->at(0, 0))
                || norm->at(0, 0) > tolerance_ * rhs_norm) {
                throw std::runtime_error("Ginkgo solver did not reach the requested FEM residual tolerance");
            }
        }
        if (host != exec_) host->copy_from(exec_.get(), n, x->get_const_values(), result.data());
        phase(3);
    }
};

NB_MODULE(_neofoam_fem_ginkgo, m)
{
    nb::class_<Solver>(m, "Solver")
        .def(nb::init<const char*, int, double, int, const char*, const char*, int, int,
                      int, const char*, int, double, int, double, bool, bool>(),
             nb::arg("executor"), nb::arg("device"), nb::arg("rtol"), nb::arg("max_iterations"),
             nb::arg("solver"), nb::arg("preconditioner"), nb::arg("coarse_rows"),
             nb::arg("block_size"), nb::arg("levels") = 10, nb::arg("cycle") = "v",
             nb::arg("smoother_iters") = 1, nb::arg("smoother_relax") = 0.9,
             nb::arg("pgm_iterations") = 15, nb::arg("pgm_unassigned") = 0.05,
             nb::arg("deterministic") = true, nb::arg("skip_sorting") = false)
        .def("solve", &Solver::solve, nb::arg("rows"), nb::arg("cols"), nb::arg("values"),
             nb::arg("rhs"), nb::arg("result"), nb::arg("profile") = nb::none());
}
