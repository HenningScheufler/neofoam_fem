#include <ginkgo/ginkgo.hpp>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <memory>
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
    Solver(const char* executor, int device, double tolerance, int max_iterations, bool jacobi)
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

        auto cg = gko::solver::Cg<double>::build().with_criteria(
            gko::stop::Iteration::build().with_max_iters(max_iterations),
            gko::stop::ResidualNorm<double>::build().with_reduction_factor(tolerance));
        if (jacobi) {
            cg.with_preconditioner(gko::preconditioner::Jacobi<double, gko::int32>::build()
                                       .with_max_block_size(1u));
        }
        factory_ = cg.on(exec_);
    }

    void solve(Vector<const gko::int32> rows, Vector<const gko::int32> cols,
               Vector<const double> values, Vector<const double> rhs, Vector<double> result) const
    {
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
        auto matrix = gko::share(Csr::create(
            exec_, gko::dim<2>{n, n},
            gko::array<double>(host, values.data(), values.data() + values.size()),
            gko::array<gko::int32>(host, cols.data(), cols.data() + cols.size()),
            gko::array<gko::int32>(host, rows.data(), rows.data() + rows.size())));
        auto b = Dense::create(exec_, vector_size,
                               gko::array<double>(host, rhs.data(), rhs.data() + n), 1);
        auto x = Dense::create(exec_, vector_size);
        x->fill(0.0);
        auto norm = Dense::create(host, gko::dim<2>{1, 1});
        b->compute_norm2(norm.get());
        const auto rhs_norm = norm->at(0, 0);
        if (!std::isfinite(rhs_norm)) {
            throw std::runtime_error("Ginkgo FEM right-hand side has a non-finite norm");
        }
        if (rhs_norm != 0.0) {
            factory_->generate(matrix)->apply(b.get(), x.get());
            auto residual = gko::clone(b);
            auto minus_one = gko::initialize<Dense>({-1.0}, exec_);
            auto one = gko::initialize<Dense>({1.0}, exec_);
            matrix->apply(minus_one.get(), x.get(), one.get(), residual.get());
            residual->compute_norm2(norm.get());
            if (!std::isfinite(norm->at(0, 0))
                || norm->at(0, 0) > tolerance_ * rhs_norm) {
                throw std::runtime_error("Ginkgo CG did not reach the requested FEM residual tolerance");
            }
        }
        host->copy_from(exec_.get(), n, x->get_const_values(), result.data());
    }
};

NB_MODULE(_neofoam_fem_ginkgo, m)
{
    nb::class_<Solver>(m, "Solver")
        .def(nb::init<const char*, int, double, int, bool>())
        .def("solve", &Solver::solve);
}
