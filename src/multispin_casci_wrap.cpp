#include "multispin_casci_wrap.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>

#include "block2_casci_wrap.h"
#include "common_vars.h"   // out_stream

multispin_casci_wrap::multispin_casci_wrap(std::vector<std::unique_ptr<casci_solver>> solvers) {
    for (std::unique_ptr<casci_solver>& ci : solvers) {
        const int n = ci->n_states();
        blocks_.push_back({std::move(ci), n_s_, n, (double)n});
        n_s_ += n;
    }
    w_sum_ = n_s_;
    E_states_.assign(n_s_, 0.0);
}

const multispin_casci_wrap::block& multispin_casci_wrap::block_of(int i) const {
    size_t k = blocks_.size() - 1;
    while (k > 0 && i < blocks_[k].first)
        k--;
    return blocks_[k];
}

// ----------------------- configuration / lifecycle -----------------------------------
void multispin_casci_wrap::init_state_storage(int, int i_set) {
    for (block& b : blocks_)
        b.ci->init_state_storage(b.n_s, i_set);
}
bool multispin_casci_wrap::has_coef(int i_set) const {
    return std::all_of(blocks_.begin(), blocks_.end(),
                       [i_set](const block& b) { return b.ci->has_coef(i_set); });
}
void multispin_casci_wrap::set_act_rep_num(int* rep_num) {
    for (block& b : blocks_)
        b.ci->set_act_rep_num(rep_num);
}
void multispin_casci_wrap::import_integrals(double* aaaa, double* f_act, double e_core) {
    for (block& b : blocks_)
        b.ci->import_integrals(aaaa, f_act, e_core);
}
void multispin_casci_wrap::import_lambda(double* lambda_act, double lambda_core) {
    for (block& b : blocks_)
        b.ci->import_lambda(lambda_act, lambda_core);
}
void multispin_casci_wrap::PT2_import_data(double*, double*, double*, double*, double*, double) {
    fprintf(out_stream, "ERROR: averaging over several mult with CISOLVER=dmrg does not support the import"
                        " of PT2 corrections; use cisolver=aldet\n");
    exit(EXIT_FAILURE);
}
void multispin_casci_wrap::set_localization(const double* U) {
    for (block& b : blocks_)
        b.ci->set_localization(U);
}
void multispin_casci_wrap::set_active_rotation(const double* R) {
    for (block& b : blocks_)
        b.ci->set_active_rotation(R);
}
void multispin_casci_wrap::set_report_rotation(const double* U) {
    for (block& b : blocks_)
        b.ci->set_report_rotation(U);
}
bool multispin_casci_wrap::report_rotation(std::vector<double>& U) const {
    return blocks_[0].ci->report_rotation(U);   // every block holds the same one
}
void multispin_casci_wrap::set_state_weights(const double* w, int) {
    w_sum_ = 0.0;
    for (block& b : blocks_) {
        b.w = b.n_s;   // no weights: all states equal
        if (w != nullptr) {
            b.w = 0.0;
            for (int i = 0; i < b.n_s; i++)
                b.w += w[b.first + i];
        }
        // A block of weight 0 averages with equal weights: a slice of zeros cannot be normalized.
        b.ci->set_state_weights(w != nullptr && b.w > 0.0 ? w + b.first : nullptr, b.n_s);
        w_sum_ += b.w;
    }
}

// ----------------------- solve --------------------------------------------------------
int multispin_casci_wrap::solve(int primary, int read, bool use_prev_guess) {
    int n = 0;
    for (block& b : blocks_)
        n = std::max(n, b.ci->solve(primary, read, use_prev_guess));
    return n;
}

// ----------------------- reduced density matrices --------------------------------------
void multispin_casci_wrap::calc_DM_diag(double* gamma, int a) {
    const size_t blk = (size_t)n_act() * n_act();
    for (block& b : blocks_)
        b.ci->calc_DM_diag(gamma + b.first * blk, a);
}
void multispin_casci_wrap::G_calc(double* GAMMA) {
    const size_t n = n_act(), blk = n * n * n * n;
    std::vector<double> scr(blk);
    std::fill(GAMMA, GAMMA + blk, 0.0);
    for (block& b : blocks_) {
        if (b.w <= 0.0)
            continue;
        b.ci->G_calc(scr.data());
        const double c = b.w / w_sum_;
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < blk; k++)
            GAMMA[k] += c * scr[k];
    }
}
// Adds the n_b x n_b state matrix of every block to the n_s x n_s one of the run; the elements
// between two spins stay as the caller left them.
void multispin_casci_wrap::add_dm_blocks(void (casci_solver::*calc)(double*, int, int), double* g,
                                         int a, int b) {
    const size_t blk = (size_t)n_act() * n_act();
    for (block& bl : blocks_) {
        std::vector<double> scr(blk * bl.n_s * bl.n_s, 0.0);
        (bl.ci.get()->*calc)(scr.data(), a, b);
        for (int i = 0; i < bl.n_s; i++)
            for (int j = 0; j < bl.n_s; j++) {
                const double* s = scr.data() + ((size_t)i * bl.n_s + j) * blk;
                double* d = g + ((size_t)(bl.first + i) * n_s_ + bl.first + j) * blk;
                for (size_t k = 0; k < blk; k++)
                    d[k] += s[k];
            }
    }
}
void multispin_casci_wrap::calc_DMA(double* g, int a, int b) { add_dm_blocks(&casci_solver::calc_DMA, g, a, b); }
void multispin_casci_wrap::calc_DMB(double* g, int a, int b) { add_dm_blocks(&casci_solver::calc_DMB, g, a, b); }

// ----------------------- queries --------------------------------------------------------
int    multispin_casci_wrap::n_act()    const { return blocks_[0].ci->n_act(); }
int    multispin_casci_wrap::n_states() const { return n_s_; }
int    multispin_casci_wrap::mult()     const { return 0; }
double multispin_casci_wrap::E_core()   const { return blocks_[0].ci->E_core(); }
double multispin_casci_wrap::E_state(int i)  const { const block& b = block_of(i); return b.ci->E_state(i - b.first); }
double multispin_casci_wrap::S2_state(int i) const { const block& b = block_of(i); return b.ci->S2_state(i - b.first); }
double multispin_casci_wrap::L2_state(int i) const { const block& b = block_of(i); return b.ci->L2_state(i - b.first); }
double multispin_casci_wrap::P_state(int i)  const { const block& b = block_of(i); return b.ci->P_state(i - b.first); }
double* multispin_casci_wrap::E_states_ptr() const {
    for (int i = 0; i < n_s_; i++)
        E_states_[i] = E_state(i);
    return E_states_.data();
}

// NaN (not measured) in any block stays NaN.
static double max_or_nan(double a, double b) {
    return std::isnan(a) || std::isnan(b) ? std::numeric_limits<double>::quiet_NaN() : std::max(a, b);
}

double multispin_casci_wrap::last_solve_resid() const {
    double r = 0.0;
    for (const block& b : blocks_)
        r = max_or_nan(r, b.ci->last_solve_resid());
    return r;
}
bool multispin_casci_wrap::last_solve_hit_max() const {
    return std::any_of(blocks_.begin(), blocks_.end(),
                       [](const block& b) { return b.ci->last_solve_hit_max(); });
}
double multispin_casci_wrap::last_order_drift() const {
    double r = std::numeric_limits<double>::quiet_NaN();
    for (const block& b : blocks_)
        r = std::fmax(r, b.ci->last_order_drift());   // fmax drops the NaN of a block with nothing pinned
    return r;
}
double multispin_casci_wrap::last_solve_dw() const {
    double r = 0.0;
    for (const block& b : blocks_)
        r = max_or_nan(r, b.ci->last_solve_dw());
    return r;
}
double multispin_casci_wrap::last_solve_trunc_de() const {
    double r = 0.0;
    for (const block& b : blocks_)
        if (b.w > 0.0)
            r = std::max(r, b.ci->last_solve_trunc_de());
    return r;
}
double multispin_casci_wrap::energy_resolution() const {
    double r = 0.0;
    for (const block& b : blocks_)
        r = std::max(r, b.ci->energy_resolution());
    return r;
}
bool multispin_casci_wrap::last_solve_cold() const {
    return std::any_of(blocks_.begin(), blocks_.end(),
                       [](const block& b) { return b.w > 0.0 && b.ci->last_solve_cold(); });
}

// ----------------------- IO / diagnostics ------------------------------------------------
void multispin_casci_wrap::gen_ext_ind() {
    for (block& b : blocks_)
        b.ci->gen_ext_ind();
}
void multispin_casci_wrap::print_states(int a, int, int print) {
    for (block& b : blocks_) {
        if (print && b.first > 0)
            fprintf(out_stream, "\n");
        b.ci->print_states(a, b.n_s, print);
    }
}
void multispin_casci_wrap::write_civec(int, char*) { /* MPS write-out deferred */ }

// ----------------------- DMRG factory ------------------------------------------------------
std::unique_ptr<casci_solver> make_dmrg_solver(int n_act, int na, int nb, int mult, int n_s,
                                               int print_number, const dmrg_par& cfg,
                                               const std::vector<spin_block>& blocks) {
    if (blocks.empty())
        return std::make_unique<block2_casci_wrap>(n_act, na, nb, mult, n_s, print_number, cfg);

    std::vector<std::unique_ptr<casci_solver>> solvers;
    int first = 0;
    for (const spin_block& b : blocks) {
        solvers.push_back(std::make_unique<block2_casci_wrap>(n_act, na, nb, b.mult, b.n_s, print_number,
                                                              cfg, first, "_mult" + std::to_string(b.mult)));
        first += b.n_s;
    }
    return std::make_unique<multispin_casci_wrap>(std::move(solvers));
}
