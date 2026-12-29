"""Metal kernels for the uniaxial recursion on Apple GPU (``mps``) tensors.

Private to ``refloxide.torch``: ``forward`` and ``vjp`` compute what
``refloxide_tmm::points`` computes on the CPU, for float32 tensors on ``mps``,
with one Metal compute kernel each, compiled once on first use through
``torch.mps.compile_shader`` with the default (safe) math mode.

The arithmetic follows ``refloxide_tmm::kernel::solve_point_hoisted`` (value)
and ``solve_point_recursive_vjp`` (value and gradient), as ported to wgsl in
``refloxide-gpu`` (``recursive_vjp.wgsl``). Everything around the kernels is
torch operations that run natively on ``mps``: packing the layer records,
ordering points by stack, cutting blocks and reducing gradient rows per stack.

Reverse pass: points are ordered by stack (a stable sort, skipped when the
stack indices are already non-decreasing) and cut into blocks of at most
``MAX_BLOCK`` consecutive points on one stack. One thread evaluates one
block: it keeps the amplitudes entering each interface in its own slice of a
device scratch tensor (``n_rows`` entries of two complex numbers) and sums
the block's gradient rows in place into its own row of a block-gradient
tensor, so no memory is shared. The rows are then summed per stack with
``index_add_``. Blocks are split across dispatches so that scratch plus
block rows of one dispatch stay under ``BUDGET_BYTES``; both tensors are
reused by the dispatches of one call and released when it returns.
"""

from __future__ import annotations

import functools
import math

import torch

from refloxide.rust import HC_EV_ANGSTROM

_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

// Complex numbers are float2 as (re, im).
typedef float2 C;
constant C ONE = C(1.0f, 0.0f);
constant C ZERO = C(0.0f, 0.0f);

static inline C cmul(C a, C b) {
    return C(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

static inline C cdiv(C a, C b) {
    float n = b.x * b.x + b.y * b.y;
    return C((a.x * b.x + a.y * b.y) / n, (a.y * b.x - a.x * b.y) / n);
}

static inline C cexp(C z) {
    float e = exp(z.x);
    return C(e * cos(z.y), e * sin(z.y));
}

static inline C conjugate(C z) {
    return C(z.x, -z.y);
}

static inline bool is_zero(C z) {
    return z.x == 0.0f && z.y == 0.0f;
}

// Principal square root without cancellation on either half-plane; a zero
// imaginary part of either sign counts as +0, and sqrt(0) = 0.
static inline C csqrt(C z) {
    float r = length(z);
    if (r == 0.0f) {
        return ZERO;
    }
    float t = sqrt(0.5f * (r + abs(z.x)));
    if (z.x >= 0.0f) {
        return C(t, z.y / (2.0f * t));
    }
    return C(abs(z.y) / (2.0f * t), z.y >= 0.0f ? t : -t);
}

// Layer record: chi_o, chi_e, thickness, sigma (six floats per row).
struct Layer {
    C chi_o;
    C chi_e;
    float thickness;
    float sigma;
};

struct Modes {
    C e_o;
    C one_nu;
    C k_o;
    C k_e;
    C z;
    C x_e;
    C pi;
};

// Holomorphic adjoints of one layer's mode quantities and inputs.
struct Adj {
    C k_o;
    C k_e;
    C z;
    C x_e;
    C pi;
    C chi_o;
    C chi_e;
};

struct Iface {
    C r_s;
    C r_p;
    C c_s;
    C c_p;
    C s;
    C z;
};

static inline Layer load(device const float* rec, uint row) {
    device const float* p = rec + 6 * row;
    Layer l;
    l.chi_o = C(p[0], p[1]);
    l.chi_e = C(p[2], p[3]);
    l.thickness = p[4];
    l.sigma = p[5];
    return l;
}

static inline Modes modes(Layer l, float kzv2, float k0sq) {
    Modes m;
    m.e_o = ONE + l.chi_o;
    m.one_nu = ONE + cdiv(l.chi_e - l.chi_o, m.e_o);
    m.x_e = l.chi_e * k0sq + C(kzv2, 0.0f);
    m.k_o = csqrt(l.chi_o * k0sq + C(kzv2, 0.0f));
    m.k_e = cdiv(csqrt(cmul(m.one_nu, m.x_e)), m.one_nu);
    m.z = cdiv(m.k_e, m.e_o);
    m.pi = l.chi_o + l.chi_e + cmul(l.chi_o, l.chi_e);
    return m;
}

// Fresnel coefficients between `la` (above) and `lb` (below).
static inline Iface fresnel(Layer la, Modes ma, Layer lb, Modes mb, float k0sq) {
    float s2 = -2.0f * lb.sigma * lb.sigma;
    Iface f;
    f.s = ma.k_o + mb.k_o;
    f.c_s = cdiv(cexp(cmul(ma.k_o, mb.k_o) * s2) * k0sq, cmul(f.s, f.s));
    C num = (la.chi_e - lb.chi_e) * k0sq + cmul(ma.x_e, mb.pi) - cmul(mb.x_e, ma.pi);
    f.z = ma.z + mb.z;
    f.c_p = cdiv(cexp(cmul(ma.k_e, mb.k_e) * s2),
                 cmul(cmul(ONE + ma.pi, ONE + mb.pi), cmul(f.z, f.z)));
    f.r_s = cmul(la.chi_o - lb.chi_o, f.c_s);
    f.r_p = cmul(num, f.c_p);
    return f;
}

// exp(2 i k d) with two_d = 2 d.
static inline C phase(C k, float two_d) {
    return cexp(C(-k.y * two_d, k.x * two_d));
}

static inline Adj adj_zero() {
    Adj a = {ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO};
    return a;
}

// Pulls a finished mode adjoint back to the layer's chi (added to row `g`)
// and returns its contribution to kzv2_bar.
static inline C finish(Layer l, Modes m, Adj a, float k0sq, device float* g) {
    C k_e_bar = a.k_e + cdiv(a.z, m.e_o);
    C e_o_bar = -cdiv(cmul(a.z, m.z), m.e_o);
    // A root of exactly zero passes no adjoint, so kz = 0 stays finite.
    C b_bar = ZERO;
    if (!is_zero(m.k_e)) {
        b_bar = cdiv(k_e_bar, cmul(m.k_e, cmul(m.one_nu, m.one_nu)) * 2.0f);
    }
    C nu_bar = cmul(b_bar, m.x_e) - cdiv(cmul(k_e_bar, m.k_e), m.one_nu);
    C x_e_bar = a.x_e + cmul(b_bar, m.one_nu);
    C a_bar = ZERO;
    if (!is_zero(m.k_o)) {
        a_bar = cdiv(a.k_o, m.k_o * 2.0f);
    }
    C nu_e = cdiv(nu_bar, m.e_o);
    C go = a.chi_o + a_bar * k0sq - nu_e + e_o_bar - cmul(nu_e, m.one_nu - ONE)
        + cmul(a.pi, ONE + l.chi_e);
    C ge = a.chi_e + x_e_bar * k0sq + nu_e + cmul(a.pi, ONE + l.chi_o);
    g[0] += go.x;
    g[1] += go.y;
    g[2] += ge.x;
    g[3] += ge.y;
    return a_bar + x_e_bar;
}

// (p, s) reflectance when the fronting kz is zero (vacuum at q = 0): the top
// coefficient is -1, so R = 1, or 0 if every row is vacuum.
static inline float2 grazing(device const float* rec, uint base, uint n) {
    float2 r = float2(0.0f, 0.0f);
    for (uint j = 0; j < n; j++) {
        Layer l = load(rec, base + j);
        if (!is_zero(l.chi_e)) {
            r.x = 1.0f;
        }
        if (!is_zero(l.chi_o)) {
            r.y = 1.0f;
        }
    }
    return r;
}

// Reflectance [R_pp, R_ss] of points order[offset + t], t < count.
kernel void recursion_forward(
    device float* out,
    device const float* q,
    device const int* order,
    device const int* stack_of,
    device const float* k0s,
    device const float* rec,
    constant uint& n,
    constant uint& offset,
    constant uint& count,
    constant uint& limit,
    uint t [[thread_position_in_grid]]) {
    if (t >= count) {
        return;
    }
    uint idx = uint(order[offset + t]);
    uint s = uint(stack_of[idx]);
    uint base = s * n;
    float k0 = k0s[s];
    float k0sq = k0 * k0;
    float kz = q[idx] * 0.5f;
    if (limit != 0) {
        kz = clamp(kz, -k0, k0);
    }
    float kzv2 = kz * kz;
    Layer lb = load(rec, base + n - 1);
    Modes mb = modes(lb, kzv2, k0sq);
    C x_s = ZERO;
    C x_p = ZERO;
    for (uint i = n - 1; i >= 1; i--) {
        Layer la = load(rec, base + i - 1);
        Modes ma = modes(la, kzv2, k0sq);
        Iface f = fresnel(la, ma, lb, mb, k0sq);
        C u_s = ZERO;
        C u_p = ZERO;
        if (i + 1 < n) {
            float d2 = 2.0f * lb.thickness;
            u_s = cmul(x_s, phase(mb.k_o, d2));
            u_p = cmul(x_p, phase(mb.k_e, d2));
        }
        x_s = cdiv(f.r_s + u_s, ONE + cmul(f.r_s, u_s));
        x_p = cdiv(f.r_p + u_p, ONE + cmul(f.r_p, u_p));
        lb = la;
        mb = ma;
    }
    // mb holds the fronting's modes after the loop.
    out[2 * idx] = dot(mb.k_e, mb.k_e) == 0.0f ? grazing(rec, base, n).x
                                               : min(dot(x_p, x_p), 1.0f);
    out[2 * idx + 1] = dot(mb.k_o, mb.k_o) == 0.0f ? grazing(rec, base, n).y
                                                   : min(dot(x_s, x_s), 1.0f);
}

// Gradient of sum(w * R) for blocks first_block + t, t < n_blocks. Block b
// holds the points order[block_start[b] .. block_start[b] + block_len[b]],
// all on stack block_stack[b]. Thread t owns row t of `grad` (n rows of
// [chi_o_bar, chi_e_bar, dL/dd, dL/dsigma]) and row t of `scratch` (n
// entries of the amplitudes (x_s, x_p) entering each interface from below).
kernel void recursion_vjp(
    device float* grad_q,
    device float* grad,
    device float4* scratch,
    device const float* q,
    device const float* w,
    device const int* order,
    device const int* block_start,
    device const int* block_len,
    device const int* block_stack,
    device const float* k0s,
    device const float* rec,
    constant uint& n,
    constant uint& first_block,
    constant uint& n_blocks,
    constant uint& limit,
    uint t [[thread_position_in_grid]]) {
    if (t >= n_blocks) {
        return;
    }
    uint b = first_block + t;
    uint s = uint(block_stack[b]);
    uint base = s * n;
    device float* g = grad + t * n * 6;
    device float4* sc = scratch + t * n;
    for (uint j = 0; j < n * 6; j++) {
        g[j] = 0.0f;
    }
    float k0 = k0s[s];
    float k0sq = k0 * k0;
    uint start = uint(block_start[b]);
    uint end = start + uint(block_len[b]);
    for (uint p = start; p < end; p++) {
        uint idx = uint(order[p]);
        float half_q = q[idx] * 0.5f;
        bool clamped = limit != 0 && abs(half_q) > k0;
        float kz = clamped ? (half_q > 0.0f ? k0 : -k0) : half_q;
        float kzv2 = kz * kz;

        // Bottom-up recursion; sc[i] holds the amplitudes entering
        // interface i (between rows i - 1 and i) from below.
        Layer lb = load(rec, base + n - 1);
        Modes mb = modes(lb, kzv2, k0sq);
        C x_s = ZERO;
        C x_p = ZERO;
        for (uint i = n - 1; i >= 1; i--) {
            Layer la = load(rec, base + i - 1);
            Modes ma = modes(la, kzv2, k0sq);
            Iface f = fresnel(la, ma, lb, mb, k0sq);
            sc[i] = float4(x_s, x_p);
            C u_s = ZERO;
            C u_p = ZERO;
            if (i + 1 < n) {
                float d2 = 2.0f * lb.thickness;
                u_s = cmul(x_s, phase(mb.k_o, d2));
                u_p = cmul(x_p, phase(mb.k_e, d2));
            }
            x_s = cdiv(f.r_s + u_s, ONE + cmul(f.r_s, u_s));
            x_p = cdiv(f.r_p + u_p, ONE + cmul(f.r_p, u_p));
            lb = la;
            mb = ma;
        }
        // mb holds the fronting's modes here. With kz = 0 there, R is
        // constant and the channel passes no gradient.
        bool dead_p = dot(mb.k_e, mb.k_e) == 0.0f;
        bool dead_s = dot(mb.k_o, mb.k_o) == 0.0f;
        if (dead_p && dead_s) {
            grad_q[idx] = 0.0f;
            continue;
        }
        float r_pp = dot(x_p, x_p);
        float r_ss = dot(x_s, x_s);
        C xb_s = ZERO;
        if (!(dead_s || r_ss > 1.0f)) {
            xb_s = conjugate(x_s) * w[2 * idx + 1];
        }
        C xb_p = ZERO;
        if (!(dead_p || r_pp > 1.0f)) {
            xb_p = conjugate(x_p) * w[2 * idx];
        }

        // Top-down adjoint; row i - 1 is finished once interface i is done.
        Layer la = load(rec, base);
        Modes ma = modes(la, kzv2, k0sq);
        Adj aa = adj_zero();
        C kzv2_bar = ZERO;
        for (uint i = 1; i < n; i++) {
            Layer lbb = load(rec, base + i);
            Modes mbb = modes(lbb, kzv2, k0sq);
            Adj ab = adj_zero();
            Iface f = fresnel(la, ma, lbb, mbb, k0sq);
            float d2 = 0.0f;
            C ph_s = ZERO;
            C ph_p = ZERO;
            if (i + 1 < n) {
                d2 = 2.0f * lbb.thickness;
                ph_s = phase(mbb.k_o, d2);
                ph_p = phase(mbb.k_e, d2);
            }
            float4 x_in = sc[i];
            C u_s = cmul(x_in.xy, ph_s);
            C u_p = cmul(x_in.zw, ph_p);
            C den_s = ONE + cmul(f.r_s, u_s);
            C den_p = ONE + cmul(f.r_p, u_p);
            C in_s = cdiv(xb_s, cmul(den_s, den_s));
            C in_p = cdiv(xb_p, cmul(den_p, den_p));
            C rb_s = cmul(in_s, ONE - cmul(u_s, u_s));
            C ub_s = cmul(in_s, ONE - cmul(f.r_s, f.r_s));
            C rb_p = cmul(in_p, ONE - cmul(u_p, u_p));
            C ub_p = cmul(in_p, ONE - cmul(f.r_p, f.r_p));
            // Phase through row i: d(u)/d(k) = u 2 i d, d(u)/d(d) = u 2 i k.
            C t_s = cmul(ub_s, u_s);
            C t_p = cmul(ub_p, u_p);
            C i_two_d = C(0.0f, d2);
            ab.k_o += cmul(t_s, i_two_d);
            ab.k_e += cmul(t_p, i_two_d);
            device float* gi = g + 6 * i;
            if (i + 1 < n) {
                gi[4] += -4.0f * (cmul(t_s, mbb.k_o).y + cmul(t_p, mbb.k_e).y);
            }
            xb_s = cmul(ub_s, ph_s);
            xb_p = cmul(ub_p, ph_p);
            // r_s = (chi_o[a] - chi_o[b]) c_s.
            float s2 = -2.0f * lbb.sigma * lbb.sigma;
            C two_over_s = cdiv(C(2.0f, 0.0f), f.s);
            C rbc = cmul(rb_s, f.c_s);
            aa.chi_o += rbc;
            ab.chi_o -= rbc;
            C rr = cmul(rb_s, f.r_s);
            aa.k_o += cmul(rr, mbb.k_o * s2 - two_over_s);
            ab.k_o += cmul(rr, ma.k_o * s2 - two_over_s);
            // r_p = num c_p.
            C nb = cmul(rb_p, f.c_p);
            aa.chi_e += nb * k0sq;
            ab.chi_e -= nb * k0sq;
            aa.x_e += cmul(nb, mbb.pi);
            ab.x_e -= cmul(nb, ma.pi);
            C rp = cmul(rb_p, f.r_p);
            aa.pi -= cmul(nb, mbb.x_e) + cdiv(rp, ONE + ma.pi);
            ab.pi += cmul(nb, ma.x_e) - cdiv(rp, ONE + mbb.pi);
            C two_over_z = cdiv(C(2.0f, 0.0f), f.z);
            aa.z -= cmul(rp, two_over_z);
            ab.z -= cmul(rp, two_over_z);
            aa.k_e += cmul(rp, mbb.k_e) * s2;
            ab.k_e += cmul(rp, ma.k_e) * s2;
            gi[5] += -8.0f * lbb.sigma * (cmul(rr, cmul(ma.k_o, mbb.k_o)).x
                                          + cmul(rp, cmul(ma.k_e, mbb.k_e)).x);
            kzv2_bar += finish(la, ma, aa, k0sq, g + 6 * (i - 1));
            la = lbb;
            ma = mbb;
            aa = ab;
        }
        kzv2_bar += finish(la, ma, aa, k0sq, g + 6 * (n - 1));
        grad_q[idx] = clamped ? 0.0f : 2.0f * kzv2_bar.x * kz;
    }
}
"""

#: Most points one thread of the reverse pass evaluates.
MAX_BLOCK = 32
#: Threads the block size aims for before blocks grow past one point.
TARGET_THREADS = 16_384
#: Bytes per dispatch of reverse-pass scratch and block gradient rows.
BUDGET_BYTES = 256 << 20
#: Bytes per stack row of scratch (two complex float32) and of a block
#: gradient row (six float32).
SCRATCH_ROW = 16
GRAD_ROW = 24


@functools.cache
def _library():
    """The compiled shader library; built on first use, not at import."""
    return torch.mps.compile_shader(_SOURCE)


def _records(
    layers: torch.Tensor, tensor: torch.Tensor, energies_ev: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Layer records ``(S, N, 6)`` and ``k0`` per stack, on the inputs' device.

    A record is ``[chi_o, chi_e, thickness, sigma]`` with the complex
    ``chi = conj(-2 t)`` split into real and imaginary parts, from the ``xx``
    and ``zz`` tensor entries as in ``refloxide_core::layer_coeffs``.
    """
    xx = tensor[:, :, 0, 0].resolve_conj()
    zz = tensor[:, :, 2, 2].resolve_conj()
    rec = torch.stack(
        [
            -2.0 * xx.real,
            2.0 * xx.imag,
            -2.0 * zz.real,
            2.0 * zz.imag,
            layers[:, :, 0],
            layers[:, :, 3],
        ],
        dim=-1,
    ).contiguous()
    return rec, (energies_ev * (2.0 * math.pi / HC_EV_ANGSTROM)).contiguous()


def _order(stack_index: torch.Tensor) -> torch.Tensor | None:
    """Stable order of the points by stack, or ``None`` if already ordered."""
    if bool((stack_index[1:] >= stack_index[:-1]).all()):
        return None
    return torch.argsort(stack_index, stable=True)


def _int32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.int32).contiguous()


def _check_points(n_points: int) -> None:
    """Raises ``ValueError`` when point indices do not fit the kernels' int32."""
    if n_points > torch.iinfo(torch.int32).max:
        raise ValueError(f"mps kernels take at most 2**31 - 1 points, got {n_points}")


def forward(
    q: torch.Tensor,
    stack_index: torch.Tensor,
    layers: torch.Tensor,
    tensor: torch.Tensor,
    energies_ev: torch.Tensor,
    chunk_points: int | None = None,
    clamp: bool = True,
) -> torch.Tensor:
    """Reflectance ``[R_pp, R_ss]``, shape ``(P, 2)``, of float32 ``mps`` inputs.

    Inputs as validated by ``refloxide.torch.uniaxial_reflectance``. One
    thread per point, points taken in stack order; ``chunk_points`` caps the
    points per dispatch.
    """
    n_points = q.shape[0]
    _check_points(n_points)
    out = torch.empty(n_points, 2, dtype=q.dtype, device=q.device)
    if n_points == 0:
        return out
    rec, k0 = _records(layers, tensor, energies_ev)
    order = _order(stack_index)
    if order is None:
        order = torch.arange(n_points, dtype=torch.int32, device=q.device)
    order, stack_of, q = _int32(order), _int32(stack_index), q.contiguous()
    n_rows = layers.shape[1]
    step = chunk_points or n_points
    kernel = _library().recursion_forward
    for offset in range(0, n_points, step):
        count = min(step, n_points - offset)
        kernel(
            out,
            q,
            order,
            stack_of,
            k0,
            rec,
            n_rows,
            offset,
            count,
            int(clamp),
            threads=count,
        )
    return out


def _blocks(
    stack_index: torch.Tensor, order: torch.Tensor | None, n_stacks: int, block: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(start, length, stack)`` of each block, in sorted point positions.

    A block starts at every point whose rank within its stack is a multiple
    of ``block``, so blocks never span two stacks.
    """
    sorted_index = stack_index if order is None else stack_index[order]
    counts = torch.bincount(stack_index, minlength=n_stacks)
    first = torch.cumsum(counts, 0) - counts
    position = torch.arange(stack_index.shape[0], device=stack_index.device)
    rank = position - first[sorted_index]
    start = torch.nonzero(rank % block == 0).flatten()
    end = torch.cat([start[1:], start.new_full((1,), stack_index.shape[0])])
    return start, end - start, sorted_index[start]


def vjp(
    q: torch.Tensor,
    stack_index: torch.Tensor,
    layers: torch.Tensor,
    tensor: torch.Tensor,
    energies_ev: torch.Tensor,
    grad_refl: torch.Tensor,
    chunk_points: int | None = None,
    clamp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients ``(grad_q, grad_layers, grad_tensor)`` of ``sum(grad_refl * R)``.

    Inputs as validated by ``refloxide.torch.uniaxial_reflectance``, float32
    on ``mps``, plus ``grad_refl`` ``(P, 2)`` as per-point weights in the
    column order ``[R_pp, R_ss]``. Conventions: no ``q``
    gradient where ``clamp`` acts on ``q`` and none through ``R > 1`` (both strict);
    ``layers`` gradients only in columns 0 and 3, ``tensor`` gradients only
    in ``[0, 0]`` and ``[2, 2]`` as ``-4 * chi_bar``; exact zeros elsewhere.
    ``chunk_points`` caps the points per dispatch.
    """
    n_points = q.shape[0]
    _check_points(n_points)
    n_stacks, n_rows = layers.shape[:2]
    device = q.device
    grad_q = torch.zeros(n_points, dtype=q.dtype, device=device)
    grad_layers = torch.zeros(layers.shape, dtype=layers.dtype, device=device)
    if n_points == 0:
        return grad_q, grad_layers, torch.zeros_like(tensor)

    rec, k0 = _records(layers, tensor, energies_ev)
    order = _order(stack_index)
    # Sized from the points of one dispatch, so a small chunk_points still
    # fills the GPU; block <= chunk_points follows.
    dispatch_points = min(n_points, chunk_points or n_points)
    block = max(1, min(MAX_BLOCK, -(-dispatch_points // TARGET_THREADS)))
    start, length, stack = _blocks(stack_index, order, n_stacks, block)
    n_blocks = start.shape[0]
    per_dispatch = max(1, BUDGET_BYTES // ((SCRATCH_ROW + GRAD_ROW) * n_rows))
    if chunk_points is not None:
        per_dispatch = min(per_dispatch, chunk_points // block)
    per_dispatch = min(per_dispatch, n_blocks)
    if order is None:
        order = torch.arange(n_points, dtype=torch.int32, device=device)
    order, start, length = _int32(order), _int32(start), _int32(length)
    stack_of = _int32(stack)
    q, w = q.contiguous(), grad_refl.contiguous()

    rows = torch.zeros(n_stacks, n_rows, 6, dtype=q.dtype, device=device)
    block_rows = torch.empty(per_dispatch, n_rows, 6, dtype=q.dtype, device=device)
    scratch = torch.empty(per_dispatch, n_rows, 4, dtype=q.dtype, device=device)
    kernel = _library().recursion_vjp
    for first in range(0, n_blocks, per_dispatch):
        count = min(per_dispatch, n_blocks - first)
        kernel(
            grad_q,
            block_rows,
            scratch,
            q,
            w,
            order,
            start,
            length,
            stack_of,
            k0,
            rec,
            n_rows,
            first,
            count,
            int(clamp),
            threads=count,
        )
        rows.index_add_(0, stack[first : first + count], block_rows[:count])
    del block_rows, scratch

    grad_layers[:, :, 0] = rows[:, :, 4]
    grad_layers[:, :, 3] = rows[:, :, 5]
    parts = torch.zeros(*tensor.shape, 2, dtype=q.dtype, device=device)
    parts[:, :, 0, 0] = -4.0 * rows[:, :, 0:2]
    parts[:, :, 2, 2] = -4.0 * rows[:, :, 2:4]
    return grad_q, grad_layers, torch.view_as_complex(parts)
