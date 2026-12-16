/*
 * Single-Source Pure ISO C99 AlgIR Compiled Register-Machine Core for AMDE v6.
 *
 * Strictly zero external headers (<math.h>, <stddef.h>, <stdint.h>, <stdlib.h>, <string.h>).
 * No VLAs, no -march=native, no Python.h dependency. Compiled directly into a
 * portable shared library (_algir_core.so/.dll) and included by algir_kernel.c
 * for CPython Buffer-Protocol acceleration when Python development headers exist.
 */

#ifndef AMDE_ALGIR_CORE_C
#define AMDE_ALGIR_CORE_C

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  define AMDE_API __declspec(dllexport)
#else
#  define AMDE_API __attribute__((visibility("default")))
#endif

#define ALG_EPS 1e-8
#define ALG_MAX_ABS 1e12
#define ALG_STACK_SCRATCH_DOUBLES 4096

struct amde_double_align_probe {
    char pad;
    double val;
};
#define AMDE_DOUBLE_ALIGN (offsetof(struct amde_double_align_probe, val))

/* Input vector registers 0..5, input scalar registers 6..9 */
#define REG_G 0
#define REG_X 1
#define REG_M 2
#define REG_V 3
#define REG_PREV_G 4
#define REG_PREV_X 5
#define REG_T 6
#define REG_LR 7
#define REG_GN 8
#define REG_XN 9
#define NUM_FIXED_REGS 10
#define MAX_TOTAL_REGS 96

enum AlgRegState {
    REG_UNDEF = 0,
    REG_SCALAR = 1,
    REG_VEC = 2
};

enum AlgOpcode {
    OP_CONST = 1,
    OP_NEG = 2,
    OP_ABS = 3,
    OP_SIGN = 4,
    OP_SQRT_ABS = 5,
    OP_RSQRT_SAFE = 6,
    OP_SQUARE = 7,
    OP_TANH = 8,
    OP_SOFTSIGN = 9,
    OP_LOG1P_ABS = 10,
    OP_CLIP_UNIT = 11,
    OP_EXP_NEG = 12,
    OP_RMS_NORM = 13,
    OP_MEAN_ABS = 14,
    OP_MAX_ABS = 15,
    OP_MEAN_DOT = 16,
    OP_ADD = 17,
    OP_SUB = 18,
    OP_MUL = 19,
    OP_DIV_POS = 20,
    OP_MAX = 21,
    OP_MIN = 22,
    OP_CLIP_SYM = 23,
    OP_LERP = 24
};

#pragma pack(push, 1)
typedef struct {
    uint8_t op;
    uint8_t out_is_vec;
    uint8_t a_is_vec;
    uint8_t b_is_vec;
    int32_t out_reg;
    int32_t a_reg;
    int32_t b_reg;
    int32_t c_reg;
    uint32_t flags;
    double imm;
} AlgInstr;
#pragma pack(pop)

static inline int amde_check_finite_bounded(double val) {
    return isfinite(val) && fabs(val) <= ALG_MAX_ABS;
}

static inline double amde_clamp_scalar(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static int amde_ptrs_overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) {
        return 0;
    }
    uintptr_t a_start = (uintptr_t)a;
    uintptr_t b_start = (uintptr_t)b;
    if (a_start <= b_start) {
        return (b_start - a_start) < (uintptr_t)a_bytes;
    }
    return (a_start - b_start) < (uintptr_t)b_bytes;
}

static int amde_exec_slice(
    const AlgInstr *instrs,
    int64_t count,
    int64_t dim,
    int32_t n_regs,
    double **vec_regs,
    double *scalar_regs,
    uint8_t *reg_state
) {
    int64_t k;
    int64_t i;
    if (count <= 0) {
        return 0;
    }
    if (!instrs) {
        return -1;
    }
    for (k = 0; k < count; ++k) {
        const AlgInstr *in = &instrs[k];
        if (in->out_reg < NUM_FIXED_REGS || in->out_reg >= n_regs || in->out_reg >= MAX_TOTAL_REGS) {
            return -1;
        }
        if (in->out_is_vec > 1 || in->a_is_vec > 1 || in->b_is_vec > 1) {
            return -1;
        }
        if (in->out_is_vec && !vec_regs[in->out_reg]) {
            return -1;
        }
        if (in->op == OP_CONST) {
            if (in->out_is_vec != 0) {
                return -1;
            }
            double v = in->imm;
            if (!amde_check_finite_bounded(v)) return -2;
            scalar_regs[in->out_reg] = v;
            reg_state[in->out_reg] = REG_SCALAR;
            continue;
        }
        if (in->a_reg < 0 || in->a_reg >= n_regs || in->a_reg >= MAX_TOTAL_REGS) {
            return -1;
        }

        if (in->op == OP_RMS_NORM) {
            if (in->out_is_vec != 0 || in->a_is_vec != 1 || reg_state[in->a_reg] != REG_VEC) {
                return -1;
            }
            const double *u = vec_regs[in->a_reg];
            if (!u) return -1;
            double acc = 0.0;
            for (i = 0; i < dim; ++i) {
                acc += u[i] * u[i];
            }
            double val = sqrt((acc / (double)dim) + ALG_EPS);
            if (!amde_check_finite_bounded(val)) return -2;
            scalar_regs[in->out_reg] = val;
            reg_state[in->out_reg] = REG_SCALAR;
            continue;
        }
        if (in->op == OP_MEAN_ABS) {
            if (in->out_is_vec != 0 || in->a_is_vec != 1 || reg_state[in->a_reg] != REG_VEC) {
                return -1;
            }
            const double *u = vec_regs[in->a_reg];
            if (!u) return -1;
            double acc = 0.0;
            for (i = 0; i < dim; ++i) {
                acc += fabs(u[i]);
            }
            double val = acc / (double)dim;
            if (!amde_check_finite_bounded(val)) return -2;
            scalar_regs[in->out_reg] = val;
            reg_state[in->out_reg] = REG_SCALAR;
            continue;
        }
        if (in->op == OP_MAX_ABS) {
            if (in->out_is_vec != 0 || in->a_is_vec != 1 || reg_state[in->a_reg] != REG_VEC) {
                return -1;
            }
            const double *u = vec_regs[in->a_reg];
            if (!u) return -1;
            double mx = 0.0;
            for (i = 0; i < dim; ++i) {
                double av = fabs(u[i]);
                if (!isfinite(av)) return -2;
                if (av > mx) mx = av;
            }
            if (!amde_check_finite_bounded(mx)) return -2;
            scalar_regs[in->out_reg] = mx;
            reg_state[in->out_reg] = REG_SCALAR;
            continue;
        }
        if (in->op == OP_MEAN_DOT) {
            if (in->b_reg < 0 || in->b_reg >= n_regs || in->b_reg >= MAX_TOTAL_REGS) return -1;
            if (in->out_is_vec != 0 || in->a_is_vec != 1 || in->b_is_vec != 1 ||
                reg_state[in->a_reg] != REG_VEC || reg_state[in->b_reg] != REG_VEC) {
                return -1;
            }
            const double *a = vec_regs[in->a_reg];
            const double *b = vec_regs[in->b_reg];
            if (!a || !b) return -1;
            double acc = 0.0;
            for (i = 0; i < dim; ++i) {
                acc += a[i] * b[i];
            }
            double val = acc / (double)dim;
            if (!amde_check_finite_bounded(val)) return -2;
            scalar_regs[in->out_reg] = val;
            reg_state[in->out_reg] = REG_SCALAR;
            continue;
        }

        if (in->op >= OP_NEG && in->op <= OP_EXP_NEG) {
            if (in->out_is_vec) {
                if (in->a_is_vec != 1 || reg_state[in->a_reg] != REG_VEC) {
                    return -1;
                }
                const double *u = vec_regs[in->a_reg];
                double *out = vec_regs[in->out_reg];
                if (!u || !out) return -1;
                switch (in->op) {
                    case OP_NEG:
                        for (i = 0; i < dim; ++i) {
                            double r = -u[i];
                            if (!amde_check_finite_bounded(r)) return -2;
                            out[i] = r;
                        }
                        break;
                    case OP_ABS:
                        for (i = 0; i < dim; ++i) {
                            double r = fabs(u[i]);
                            if (!amde_check_finite_bounded(r)) return -2;
                            out[i] = r;
                        }
                        break;
                    case OP_SIGN:
                        for (i = 0; i < dim; ++i) {
                            double uv = u[i];
                            if (!isfinite(uv)) return -2;
                            out[i] = (uv > 0.0) ? 1.0 : ((uv < 0.0) ? -1.0 : 0.0);
                        }
                        break;
                    case OP_SQRT_ABS:
                        for (i = 0; i < dim; ++i) {
                            double r = sqrt(fabs(u[i]));
                            if (!amde_check_finite_bounded(r)) return -2;
                            out[i] = r;
                        }
                        break;
                    case OP_RSQRT_SAFE:
                        for (i = 0; i < dim; ++i) {
                            double r = 1.0 / sqrt(fabs(u[i]) + ALG_EPS);
                            if (!amde_check_finite_bounded(r)) return -2;
                            out[i] = r;
                        }
                        break;
                    case OP_SQUARE:
                        for (i = 0; i < dim; ++i) {
                            double uc = amde_clamp_scalar(u[i], -1e6, 1e6);
                            double r = uc * uc;
                            if (!amde_check_finite_bounded(r)) return -2;
                            out[i] = r;
                        }
                        break;
                    case OP_TANH:
                        for (i = 0; i < dim; ++i) {
                            double r = tanh(u[i]);
                            if (!amde_check_finite_bounded(r)) return -2;
                            out[i] = r;
                        }
                        break;
                    case OP_SOFTSIGN:
                        for (i = 0; i < dim; ++i) {
                            double uv = u[i];
                            double r = uv / (1.0 + fabs(uv));
                            if (!amde_check_finite_bounded(r)) return -2;
                            out[i] = r;
                        }
                        break;
                    case OP_LOG1P_ABS:
                        for (i = 0; i < dim; ++i) {
                            double r = log1p(fabs(u[i]));
                            if (!amde_check_finite_bounded(r)) return -2;
                            out[i] = r;
                        }
                        break;
                    case OP_CLIP_UNIT:
                        for (i = 0; i < dim; ++i) {
                            double uv = u[i];
                            if (!isfinite(uv)) return -2;
                            out[i] = amde_clamp_scalar(uv, -1.0, 1.0);
                        }
                        break;
                    case OP_EXP_NEG:
                        for (i = 0; i < dim; ++i) {
                            double au = fabs(u[i]);
                            if (!isfinite(au)) return -2;
                            double r = exp(-(au > 80.0 ? 80.0 : au));
                            if (!amde_check_finite_bounded(r)) return -2;
                            out[i] = r;
                        }
                        break;
                    default:
                        return -1;
                }
                reg_state[in->out_reg] = REG_VEC;
            } else {
                if (in->a_is_vec != 0 || reg_state[in->a_reg] != REG_SCALAR) {
                    return -1;
                }
                double u = scalar_regs[in->a_reg];
                double r = 0.0;
                switch (in->op) {
                    case OP_NEG: r = -u; break;
                    case OP_ABS: r = fabs(u); break;
                    case OP_SIGN: r = isfinite(u) ? ((u > 0.0) ? 1.0 : ((u < 0.0) ? -1.0 : 0.0)) : NAN; break;
                    case OP_SQRT_ABS: r = sqrt(fabs(u)); break;
                    case OP_RSQRT_SAFE: r = 1.0 / sqrt(fabs(u) + ALG_EPS); break;
                    case OP_SQUARE: {
                        double uc = amde_clamp_scalar(u, -1e6, 1e6);
                        r = uc * uc;
                        break;
                    }
                    case OP_TANH: r = tanh(u); break;
                    case OP_SOFTSIGN: r = u / (1.0 + fabs(u)); break;
                    case OP_LOG1P_ABS: r = log1p(fabs(u)); break;
                    case OP_CLIP_UNIT: r = isfinite(u) ? amde_clamp_scalar(u, -1.0, 1.0) : NAN; break;
                    case OP_EXP_NEG: {
                        double au = fabs(u);
                        r = isfinite(au) ? exp(-(au > 80.0 ? 80.0 : au)) : NAN;
                        break;
                    }
                    default: return -1;
                }
                if (!amde_check_finite_bounded(r)) return -2;
                scalar_regs[in->out_reg] = r;
                reg_state[in->out_reg] = REG_SCALAR;
            }
            continue;
        }

        if (in->b_reg < 0 || in->b_reg >= n_regs || in->b_reg >= MAX_TOTAL_REGS) return -1;

        if (in->op == OP_LERP) {
            if (in->c_reg < 0 || in->c_reg >= n_regs || in->c_reg >= MAX_TOTAL_REGS) return -1;
            if (reg_state[in->c_reg] != REG_SCALAR) return -1;
            if (in->out_is_vec) {
                if (!in->a_is_vec && !in->b_is_vec) return -1;
            } else {
                if (in->a_is_vec || in->b_is_vec) return -1;
            }
            if ((in->a_is_vec ? reg_state[in->a_reg] != REG_VEC : reg_state[in->a_reg] != REG_SCALAR) ||
                (in->b_is_vec ? reg_state[in->b_reg] != REG_VEC : reg_state[in->b_reg] != REG_SCALAR)) {
                return -1;
            }
            double w_raw = scalar_regs[in->c_reg];
            if (!isfinite(w_raw)) return -2;
            double w = amde_clamp_scalar(w_raw, 0.0, 1.0);
            double omw = 1.0 - w;
            if (!in->out_is_vec) {
                double av = scalar_regs[in->a_reg];
                double bv = scalar_regs[in->b_reg];
                double r = omw * av + w * bv;
                if (!amde_check_finite_bounded(r)) return -2;
                scalar_regs[in->out_reg] = r;
                reg_state[in->out_reg] = REG_SCALAR;
            } else {
                const double *ap = in->a_is_vec ? vec_regs[in->a_reg] : NULL;
                const double *bp = in->b_is_vec ? vec_regs[in->b_reg] : NULL;
                if ((in->a_is_vec && !ap) || (in->b_is_vec && !bp)) return -1;
                double as = in->a_is_vec ? 0.0 : scalar_regs[in->a_reg];
                double bs = in->b_is_vec ? 0.0 : scalar_regs[in->b_reg];
                double *out = vec_regs[in->out_reg];
                if (!out) return -1;
                for (i = 0; i < dim; ++i) {
                    double av = ap ? ap[i] : as;
                    double bv = bp ? bp[i] : bs;
                    double r = omw * av + w * bv;
                    if (!amde_check_finite_bounded(r)) return -2;
                    out[i] = r;
                }
                reg_state[in->out_reg] = REG_VEC;
            }
            continue;
        }

        if (!in->out_is_vec) {
            if (in->a_is_vec != 0 || in->b_is_vec != 0 ||
                reg_state[in->a_reg] != REG_SCALAR || reg_state[in->b_reg] != REG_SCALAR) {
                return -1;
            }
            double av = scalar_regs[in->a_reg];
            double bv = scalar_regs[in->b_reg];
            double r = 0.0;
            switch (in->op) {
                case OP_ADD: r = av + bv; break;
                case OP_SUB: r = av - bv; break;
                case OP_MUL: r = av * bv; break;
                case OP_DIV_POS: r = av / (fabs(bv) + ALG_EPS); break;
                case OP_MAX: r = (isfinite(av) && isfinite(bv)) ? (av > bv ? av : bv) : NAN; break;
                case OP_MIN: r = (isfinite(av) && isfinite(bv)) ? (av < bv ? av : bv) : NAN; break;
                case OP_CLIP_SYM: {
                    double bound = fabs(bv) + ALG_EPS;
                    r = (isfinite(av) && isfinite(bound)) ? amde_clamp_scalar(av, -bound, bound) : NAN;
                    break;
                }
                default: return -1;
            }
            if (!amde_check_finite_bounded(r)) return -2;
            scalar_regs[in->out_reg] = r;
            reg_state[in->out_reg] = REG_SCALAR;
        } else {
            if (!in->a_is_vec && !in->b_is_vec) return -1;
            if ((in->a_is_vec ? reg_state[in->a_reg] != REG_VEC : reg_state[in->a_reg] != REG_SCALAR) ||
                (in->b_is_vec ? reg_state[in->b_reg] != REG_VEC : reg_state[in->b_reg] != REG_SCALAR)) {
                return -1;
            }
            const double *ap = in->a_is_vec ? vec_regs[in->a_reg] : NULL;
            const double *bp = in->b_is_vec ? vec_regs[in->b_reg] : NULL;
            if ((in->a_is_vec && !ap) || (in->b_is_vec && !bp)) return -1;
            double as = in->a_is_vec ? 0.0 : scalar_regs[in->a_reg];
            double bs = in->b_is_vec ? 0.0 : scalar_regs[in->b_reg];
            double *out = vec_regs[in->out_reg];
            if (!out) return -1;
            switch (in->op) {
                case OP_ADD:
                    for (i = 0; i < dim; ++i) {
                        double r = (ap ? ap[i] : as) + (bp ? bp[i] : bs);
                        if (!amde_check_finite_bounded(r)) return -2;
                        out[i] = r;
                    }
                    break;
                case OP_SUB:
                    for (i = 0; i < dim; ++i) {
                        double r = (ap ? ap[i] : as) - (bp ? bp[i] : bs);
                        if (!amde_check_finite_bounded(r)) return -2;
                        out[i] = r;
                    }
                    break;
                case OP_MUL:
                    for (i = 0; i < dim; ++i) {
                        double r = (ap ? ap[i] : as) * (bp ? bp[i] : bs);
                        if (!amde_check_finite_bounded(r)) return -2;
                        out[i] = r;
                    }
                    break;
                case OP_DIV_POS:
                    for (i = 0; i < dim; ++i) {
                        double r = (ap ? ap[i] : as) / (fabs(bp ? bp[i] : bs) + ALG_EPS);
                        if (!amde_check_finite_bounded(r)) return -2;
                        out[i] = r;
                    }
                    break;
                case OP_MAX:
                    for (i = 0; i < dim; ++i) {
                        double av = ap ? ap[i] : as;
                        double bv = bp ? bp[i] : bs;
                        if (!isfinite(av) || !isfinite(bv)) return -2;
                        double r = (av > bv) ? av : bv;
                        if (!amde_check_finite_bounded(r)) return -2;
                        out[i] = r;
                    }
                    break;
                case OP_MIN:
                    for (i = 0; i < dim; ++i) {
                        double av = ap ? ap[i] : as;
                        double bv = bp ? bp[i] : bs;
                        if (!isfinite(av) || !isfinite(bv)) return -2;
                        double r = (av < bv) ? av : bv;
                        if (!amde_check_finite_bounded(r)) return -2;
                        out[i] = r;
                    }
                    break;
                case OP_CLIP_SYM:
                    for (i = 0; i < dim; ++i) {
                        double av = ap ? ap[i] : as;
                        double bv = bp ? bp[i] : bs;
                        double bound = fabs(bv) + ALG_EPS;
                        if (!isfinite(av) || !isfinite(bound)) return -2;
                        double r = amde_clamp_scalar(av, -bound, bound);
                        if (!amde_check_finite_bounded(r)) return -2;
                        out[i] = r;
                    }
                    break;
                default:
                    return -1;
            }
            reg_state[in->out_reg] = REG_VEC;
        }
    }
    return 0;
}

static int amde_assign_output_reg(
    int32_t reg_idx,
    int is_vec,
    int32_t n_regs,
    int64_t dim,
    double *const *vec_regs,
    const double *scalar_regs,
    const uint8_t *reg_state,
    double *dst
) {
    int64_t i;
    if (reg_idx < 0 || reg_idx >= n_regs || reg_idx >= MAX_TOTAL_REGS || !dst) {
        return -1;
    }
    if (is_vec != 0 && is_vec != 1) {
        return -1;
    }
    if (is_vec) {
        if (reg_state[reg_idx] != REG_VEC || !vec_regs[reg_idx]) {
            return -1;
        }
        const double *src = vec_regs[reg_idx];
        for (i = 0; i < dim; ++i) {
            double val = src[i];
            if (!amde_check_finite_bounded(val)) {
                return -2;
            }
            dst[i] = val;
        }
    } else {
        if (reg_state[reg_idx] != REG_SCALAR) {
            return -1;
        }
        double v = scalar_regs[reg_idx];
        if (!amde_check_finite_bounded(v)) {
            return -2;
        }
        for (i = 0; i < dim; ++i) {
            dst[i] = v;
        }
    }
    return 0;
}

AMDE_API int amde_algir_step(
    const void *code_ptr,
    int64_t n_m,
    int64_t n_v,
    int64_t n_d,
    int32_t m_reg,
    int32_t v_reg,
    int32_t d_reg,
    int32_t m_is_vec,
    int32_t v_is_vec,
    int32_t d_is_vec,
    int32_t n_regs,
    int64_t dim,
    void *g_ptr,
    void *x_ptr,
    void *m_ptr,
    void *v_ptr,
    void *pg_ptr,
    void *px_ptr,
    double t_val,
    double lr_val,
    void *ox_ptr,
    void *om_ptr,
    void *ov_ptr,
    void *od_ptr
) {
    if (sizeof(AlgInstr) != 32 || dim <= 0 || n_regs < NUM_FIXED_REGS || n_regs > MAX_TOTAL_REGS) {
        return -1;
    }
    if ((uint64_t)dim > (uint64_t)(SIZE_MAX / sizeof(double))) {
        return -1;
    }
    if (n_m < 0 || n_v < 0 || n_d < 0) {
        return -1;
    }
    if (n_m > INT64_MAX - n_v || (n_m + n_v) > INT64_MAX - n_d) {
        return -1;
    }
    int64_t total_instrs = n_m + n_v + n_d;
    if ((uint64_t)total_instrs > (uint64_t)(SIZE_MAX / sizeof(AlgInstr))) {
        return -1;
    }
    if ((total_instrs > 0 && !code_ptr) ||
        !g_ptr || !x_ptr || !m_ptr || !v_ptr || !pg_ptr || !px_ptr ||
        !ox_ptr || !om_ptr || !ov_ptr || !od_ptr) {
        return -1;
    }
    if ((m_is_vec != 0 && m_is_vec != 1) ||
        (v_is_vec != 0 && v_is_vec != 1) ||
        (d_is_vec != 0 && d_is_vec != 1)) {
        return -1;
    }
    if (m_reg < 0 || m_reg >= n_regs ||
        v_reg < 0 || v_reg >= n_regs ||
        d_reg < 0 || d_reg >= n_regs) {
        return -1;
    }

    size_t vec_bytes = (size_t)dim * sizeof(double);
    size_t code_bytes = (size_t)total_instrs * sizeof(AlgInstr);
    const void *all_bufs[10] = {
        g_ptr, x_ptr, m_ptr, v_ptr, pg_ptr, px_ptr, ox_ptr, om_ptr, ov_ptr, od_ptr
    };
    for (int bi = 0; bi < 10; ++bi) {
        if ((((uintptr_t)all_bufs[bi]) % (uintptr_t)AMDE_DOUBLE_ALIGN) != 0) {
            return -1;
        }
    }
    for (int oi = 6; oi < 10; ++oi) {
        for (int bi = 0; bi < 10; ++bi) {
            if (oi != bi && amde_ptrs_overlap(all_bufs[oi], vec_bytes, all_bufs[bi], vec_bytes)) {
                return -1;
            }
        }
        if (code_bytes > 0 && amde_ptrs_overlap(all_bufs[oi], vec_bytes, code_ptr, code_bytes)) {
            return -1;
        }
    }

    int n_scratch = n_regs - NUM_FIXED_REGS;
    if (n_scratch > 0 && dim > INT64_MAX / (int64_t)n_scratch) {
        return -1;
    }
    int64_t scratch_elems = (int64_t)n_scratch * dim;
    if (scratch_elems > 0 && (uint64_t)scratch_elems > (uint64_t)(SIZE_MAX / sizeof(double))) {
        return -1;
    }
    double stack_scratch[ALG_STACK_SCRATCH_DOUBLES];
    double *scratch_buf = NULL;
    int heap_alloc = 0;

    if (scratch_elems > 0) {
        if (scratch_elems <= ALG_STACK_SCRATCH_DOUBLES) {
            memset(stack_scratch, 0, (size_t)scratch_elems * sizeof(double));
            scratch_buf = stack_scratch;
        } else {
            scratch_buf = (double *)calloc((size_t)scratch_elems, sizeof(double));
            if (!scratch_buf) {
                return -3;
            }
            heap_alloc = 1;
        }
    }

    double *g = (double *)g_ptr;
    double *x = (double *)x_ptr;
    double *m = (double *)m_ptr;
    double *v = (double *)v_ptr;
    double *pg = (double *)pg_ptr;
    double *px = (double *)px_ptr;
    double *ox = (double *)ox_ptr;
    double *om = (double *)om_ptr;
    double *ov = (double *)ov_ptr;
    double *od = (double *)od_ptr;

    const AlgInstr *instrs = (const AlgInstr *)code_ptr;
    double *vec_regs[MAX_TOTAL_REGS];
    double scalar_regs[MAX_TOTAL_REGS];
    uint8_t reg_state[MAX_TOTAL_REGS];
    memset(vec_regs, 0, sizeof(vec_regs));
    memset(scalar_regs, 0, sizeof(scalar_regs));
    memset(reg_state, REG_UNDEF, sizeof(reg_state));
    int64_t i;
    int r;
    int status = 0;

    vec_regs[REG_G] = g;
    vec_regs[REG_X] = x;
    vec_regs[REG_M] = m;
    vec_regs[REG_V] = v;
    vec_regs[REG_PREV_G] = pg;
    vec_regs[REG_PREV_X] = px;
    reg_state[REG_G] = REG_VEC;
    reg_state[REG_X] = REG_VEC;
    reg_state[REG_M] = REG_VEC;
    reg_state[REG_V] = REG_VEC;
    reg_state[REG_PREV_G] = REG_VEC;
    reg_state[REG_PREV_X] = REG_VEC;
    reg_state[REG_T] = REG_SCALAR;
    reg_state[REG_LR] = REG_SCALAR;
    reg_state[REG_GN] = REG_SCALAR;
    reg_state[REG_XN] = REG_SCALAR;
    for (r = NUM_FIXED_REGS; r < n_regs; ++r) {
        vec_regs[r] = scratch_buf + (int64_t)(r - NUM_FIXED_REGS) * dim;
    }

    double g_sq = 0.0;
    double x_sq = 0.0;
    if (!amde_check_finite_bounded(t_val) || !amde_check_finite_bounded(lr_val)) {
        status = -2;
    }
    for (i = 0; status == 0 && i < dim; ++i) {
        double gv = g[i];
        double xv = x[i];
        double mv = m[i];
        double vv = v[i];
        if (!amde_check_finite_bounded(gv) ||
            !amde_check_finite_bounded(xv) ||
            !amde_check_finite_bounded(mv) ||
            !amde_check_finite_bounded(vv)) {
            status = -2;
            break;
        }
        g_sq += gv * gv;
        x_sq += xv * xv;
    }

    if (status == 0) {
        scalar_regs[REG_T] = t_val;
        scalar_regs[REG_LR] = lr_val;
        scalar_regs[REG_GN] = sqrt((g_sq / (double)dim) + ALG_EPS);
        scalar_regs[REG_XN] = sqrt((x_sq / (double)dim) + ALG_EPS);

        const AlgInstr *m_instrs = (n_m > 0) ? instrs : NULL;
        const AlgInstr *v_instrs = (n_v > 0) ? (instrs + n_m) : NULL;
        const AlgInstr *d_instrs = (n_d > 0) ? (instrs + n_m + n_v) : NULL;

        status = amde_exec_slice(m_instrs, n_m, dim, n_regs, vec_regs, scalar_regs, reg_state);
        if (status == 0) {
            status = amde_assign_output_reg(m_reg, m_is_vec, n_regs, dim, vec_regs, scalar_regs, reg_state, om);
        }
        if (status == 0) {
            status = amde_exec_slice(v_instrs, n_v, dim, n_regs, vec_regs, scalar_regs, reg_state);
        }
        if (status == 0) {
            status = amde_assign_output_reg(v_reg, v_is_vec, n_regs, dim, vec_regs, scalar_regs, reg_state, ov);
        }
        if (status == 0) {
            vec_regs[REG_M] = om;
            vec_regs[REG_V] = ov;
            reg_state[REG_M] = REG_VEC;
            reg_state[REG_V] = REG_VEC;
            status = amde_exec_slice(d_instrs, n_d, dim, n_regs, vec_regs, scalar_regs, reg_state);
        }
        if (status == 0) {
            status = amde_assign_output_reg(d_reg, d_is_vec, n_regs, dim, vec_regs, scalar_regs, reg_state, od);
        }
        if (status == 0) {
            for (i = 0; i < dim; ++i) {
                double dv = od[i];
                if (!amde_check_finite_bounded(dv)) {
                    status = -2;
                    break;
                }
                double nx = x[i] - lr_val * dv;
                if (!amde_check_finite_bounded(nx)) {
                    status = -2;
                    break;
                }
                ox[i] = nx;
            }
        }
    }

    if (heap_alloc) {
        free(scratch_buf);
    }
    return status;
}

AMDE_API int amde_algir_instr_bytes(void) {
    return (int)sizeof(AlgInstr);
}

AMDE_API int amde_algir_double_align(void) {
    return (int)AMDE_DOUBLE_ALIGN;
}

AMDE_API int amde_c99_sanitize_clip_f64(
    const double *in_buf,
    double *out_buf,
    size_t n,
    double abs_limit,
    double clip_lo,
    double clip_hi,
    size_t *out_nan_count,
    size_t *out_inf_count,
    size_t *out_clipped_count
) {
    if (in_buf == NULL || out_buf == NULL || n == 0) {
        return -1;
    }
    if (!isfinite(abs_limit) || !(abs_limit > 0.0) ||
        !isfinite(clip_lo) || !isfinite(clip_hi) || !(clip_lo <= clip_hi)) {
        return -1;
    }
    if (n > SIZE_MAX / sizeof(double)) {
        return -1;
    }
    size_t n_bytes = n * sizeof(double);
    if (in_buf != out_buf && amde_ptrs_overlap(in_buf, n_bytes, out_buf, n_bytes)) {
        return -1;
    }

    size_t nan_cnt = 0;
    size_t inf_cnt = 0;
    size_t clip_cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        double v = in_buf[i];
        if (isnan(v)) {
            out_buf[i] = NAN;
            nan_cnt++;
        } else if (!isfinite(v) || fabs(v) > abs_limit) {
            out_buf[i] = NAN;
            inf_cnt++;
        } else if (v < clip_lo) {
            out_buf[i] = clip_lo;
            clip_cnt++;
        } else if (v > clip_hi) {
            out_buf[i] = clip_hi;
            clip_cnt++;
        } else {
            out_buf[i] = v;
        }
    }

    if (out_nan_count != NULL) {
        *out_nan_count = nan_cnt;
    }
    if (out_inf_count != NULL) {
        *out_inf_count = inf_cnt;
    }
    if (out_clipped_count != NULL) {
        *out_clipped_count = clip_cnt;
    }
    return 0;
}

#endif /* AMDE_ALGIR_CORE_C */
