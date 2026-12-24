#pragma once
//
// multispin_casci_wrap — casci_solver over several solvers, one per block of states of one spin.
// The states of the run are numbered block after block. Transition densities between two spins are
// zero. Everything goes through the casci_solver interface.

#include <memory>
#include <vector>

#include "casci_solver.h"
#include "inp_par_read.h"   // dmrg_par, spin_block

class multispin_casci_wrap final : public casci_solver {
    struct block {
        std::unique_ptr<casci_solver> ci;
        int    first;       // number of its state 0 in the state list of the run
        int    n_s;
        double w;           // sum of its state weights
    };
    std::vector<block> blocks_;
    int    n_s_   = 0;
    double w_sum_ = 0.0;                    // sum of all state weights
    mutable std::vector<double> E_states_;  // refilled by E_states_ptr

    const block& block_of(int i) const;     // the block that holds state i
    void add_dm_blocks(void (casci_solver::*calc)(double*, int, int), double* g, int a, int b);

public:
    // One solver per spin, in the order of the states; each knows its own number of states.
    explicit multispin_casci_wrap(std::vector<std::unique_ptr<casci_solver>> solvers);

    // --- configuration / lifecycle ---
    void init_state_storage(int n_s, int i_set) override;
    bool has_coef(int i_set) const override;
    void set_act_rep_num(int* rep_num) override;
    void import_integrals(double* aaaa, double* f_act, double e_core) override;
    void import_lambda(double* lambda_act, double lambda_core) override;
    void PT2_import_data(double* ext_T3, double* ext_T3_AB, double* ext_T2, double* ext_T2_AB,
                         double* ext_T1, double ext_T0) override;   // aborts: not supported
    void set_localization(const double* U) override;
    void set_active_rotation(const double* R) override;
    void set_report_rotation(const double* U) override;
    bool report_rotation(std::vector<double>& U) const override;
    void set_state_weights(const double* w, int n_s) override;

    // --- solve ---
    int solve(int primary, int read, bool use_prev_guess) override;

    // --- reduced density matrices ---
    void calc_DM_diag(double* gamma, int a) override;
    void G_calc(double* GAMMA) override;    // one state-averaged block; the solvers must write one too
    void calc_DMA(double* g, int a, int b) override;
    void calc_DMB(double* g, int a, int b) override;

    // --- queries ---
    int    n_act()            const override;
    int    n_states()         const override;
    int    mult()             const override;   // 0: several spins
    double E_core()           const override;
    double E_state(int i)     const override;
    double S2_state(int i)    const override;
    double L2_state(int i)    const override;
    double P_state(int i)     const override;
    double* E_states_ptr()    const override;
    // Records of the last solve: the worst block. A block of weight 0 counts neither in
    // last_solve_trunc_de nor in last_solve_cold.
    double last_solve_resid() const override;
    bool   last_solve_hit_max() const override;
    double last_order_drift() const override;
    double last_solve_dw()    const override;
    double last_solve_trunc_de() const override;
    double energy_resolution() const override;
    bool   last_solve_cold()  const override;

    // --- IO / diagnostics ---
    void gen_ext_ind() override;
    void print_states(int a, int n_s, int print) override;
    void write_civec(int i_s, char* name) override;
};

// The DMRG solver of a run: one block2_casci_wrap over mult and n_s, or, with a list of blocks, one
// per spin behind a multispin_casci_wrap (mult and n_s are then not read).
std::unique_ptr<casci_solver> make_dmrg_solver(int n_act, int na, int nb, int mult, int n_s,
                                               int print_number, const dmrg_par& cfg,
                                               const std::vector<spin_block>& blocks);
