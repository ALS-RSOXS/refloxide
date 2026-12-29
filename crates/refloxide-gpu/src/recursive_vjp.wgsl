// Reverse-mode derivative of the decoupled uniaxial-z recursion.
// Mirrors refloxide_tmm::kernel::solve_point_recursive_vjp operation for
// operation: the recursion bottom up, storing the amplitudes that enter each
// interface from below, then the adjoint top down, recomputing each layer's
// modes. Adjoints of complex intermediates are holomorphic
// (dL = 2 Re(w_bar dw)); complex numbers are vec2<f32> as (re, im).
//
// One invocation per block of consecutive points that share a stack. The
// amplitudes live in the invocation's own slice of `scratch` (n_layers
// entries of two complex numbers), so there is no layer cap; the block's
// gradient rows [chi_o_bar, chi_e_bar, dL/dd, dL/dsigma] are summed in place
// into the invocation's own slice of `grad`, so nothing is shared.

struct Layer {
    chi_o: vec2<f32>,
    chi_e: vec2<f32>,
    thickness: f32,
    sigma: f32,
}

struct Params {
    n_blocks: u32,
    n_layers: u32,
    row_pitch: u32,
    _pad: u32,
}

// Points [start, end) of the sorted point list, all on `stack`.
struct Block {
    start: u32,
    end: u32,
    stack: u32,
    k0: f32,
}

struct Modes {
    e_o: vec2<f32>,
    one_nu: vec2<f32>,
    k_o: vec2<f32>,
    k_e: vec2<f32>,
    z: vec2<f32>,
    x_e: vec2<f32>,
    pi: vec2<f32>,
}

struct Adj {
    k_o: vec2<f32>,
    k_e: vec2<f32>,
    z: vec2<f32>,
    x_e: vec2<f32>,
    pi: vec2<f32>,
    chi_o: vec2<f32>,
    chi_e: vec2<f32>,
}

struct Iface {
    r_s: vec2<f32>,
    r_p: vec2<f32>,
    c_s: vec2<f32>,
    c_p: vec2<f32>,
    s: vec2<f32>,
    z: vec2<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
// (q, w_pp, w_ss, 0) per sorted point.
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> blocks: array<Block>;
@group(0) @binding(3) var<storage, read> layers: array<Layer>;
// (R_pp, R_ss, dL/dq, 0) per sorted point.
@group(0) @binding(4) var<storage, read_write> point_out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> grad: array<f32>;
@group(0) @binding(6) var<storage, read_write> scratch: array<vec2<f32>>;

const ONE = vec2<f32>(1.0, 0.0);
const ZERO = vec2<f32>(0.0, 0.0);

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn cdiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let n = b.x * b.x + b.y * b.y;
    return vec2<f32>((a.x * b.x + a.y * b.y) / n, (a.y * b.x - a.x * b.y) / n);
}

fn cexp(z: vec2<f32>) -> vec2<f32> {
    let e = exp(z.x);
    return vec2<f32>(e * cos(z.y), e * sin(z.y));
}

fn conj(z: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(z.x, -z.y);
}

fn is_zero(z: vec2<f32>) -> bool {
    return z.x == 0.0 && z.y == 0.0;
}

// Principal square root without cancellation on either half-plane.
fn csqrt(z: vec2<f32>) -> vec2<f32> {
    let r = length(z);
    if (r == 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let t = sqrt(0.5 * (r + abs(z.x)));
    if (z.x >= 0.0) {
        return vec2<f32>(t, z.y / (2.0 * t));
    }
    return vec2<f32>(abs(z.y) / (2.0 * t), select(-t, t, z.y >= 0.0));
}

fn modes(l: Layer, kzv2: f32, k0sq: f32) -> Modes {
    let e_o = ONE + l.chi_o;
    let one_nu = ONE + cdiv(l.chi_e - l.chi_o, e_o);
    let x_e = l.chi_e * k0sq + vec2<f32>(kzv2, 0.0);
    let k_o = csqrt(l.chi_o * k0sq + vec2<f32>(kzv2, 0.0));
    let k_e = cdiv(csqrt(cmul(one_nu, x_e)), one_nu);
    let pi = l.chi_o + l.chi_e + cmul(l.chi_o, l.chi_e);
    return Modes(e_o, one_nu, k_o, k_e, cdiv(k_e, e_o), x_e, pi);
}

// Fresnel coefficients between `la` (above) and `lb` (below).
fn fresnel(la: Layer, ma: Modes, lb: Layer, mb: Modes, k0sq: f32) -> Iface {
    let s2 = -2.0 * lb.sigma * lb.sigma;
    let s = ma.k_o + mb.k_o;
    let c_s = cdiv(cexp(cmul(ma.k_o, mb.k_o) * s2) * k0sq, cmul(s, s));
    let num = (la.chi_e - lb.chi_e) * k0sq + cmul(ma.x_e, mb.pi) - cmul(mb.x_e, ma.pi);
    let z = ma.z + mb.z;
    let c_p = cdiv(
        cexp(cmul(ma.k_e, mb.k_e) * s2),
        cmul(cmul(ONE + ma.pi, ONE + mb.pi), cmul(z, z)),
    );
    return Iface(cmul(la.chi_o - lb.chi_o, c_s), cmul(num, c_p), c_s, c_p, s, z);
}

// exp(2 i k d) with two_d = 2 d.
fn phase(k: vec2<f32>, two_d: f32) -> vec2<f32> {
    return cexp(vec2<f32>(-k.y * two_d, k.x * two_d));
}

fn adj_zero() -> Adj {
    return Adj(ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO);
}

// Pulls a finished mode adjoint back to the layer's chi (added to row `g`)
// and returns its contribution to kzv2_bar.
fn finish(l: Layer, m: Modes, a: Adj, k0sq: f32, g: u32) -> vec2<f32> {
    let k_e_bar = a.k_e + cdiv(a.z, m.e_o);
    let e_o_bar = -cdiv(cmul(a.z, m.z), m.e_o);
    // A root of exactly zero passes no adjoint, so kz = 0 stays finite.
    var b_bar = ZERO;
    if (!is_zero(m.k_e)) {
        b_bar = cdiv(k_e_bar, cmul(m.k_e, cmul(m.one_nu, m.one_nu)) * 2.0);
    }
    let nu_bar = cmul(b_bar, m.x_e) - cdiv(cmul(k_e_bar, m.k_e), m.one_nu);
    let x_e_bar = a.x_e + cmul(b_bar, m.one_nu);
    var a_bar = ZERO;
    if (!is_zero(m.k_o)) {
        a_bar = cdiv(a.k_o, m.k_o * 2.0);
    }
    let nu_e = cdiv(nu_bar, m.e_o);
    let go = a.chi_o + a_bar * k0sq - nu_e + e_o_bar - cmul(nu_e, m.one_nu - ONE)
        + cmul(a.pi, ONE + l.chi_e);
    let ge = a.chi_e + x_e_bar * k0sq + nu_e + cmul(a.pi, ONE + l.chi_o);
    grad[g] += go.x;
    grad[g + 1u] += go.y;
    grad[g + 2u] += ge.x;
    grad[g + 3u] += ge.y;
    return a_bar + x_e_bar;
}

// (p, s) reflectance when the fronting kz is zero (vacuum at q = 0): the top
// coefficient is -1, so R = 1, or 0 if every row is vacuum.
fn grazing(base: u32, n: u32) -> vec2<f32> {
    var r = vec2<f32>(0.0, 0.0);
    for (var j = 0u; j < n; j = j + 1u) {
        if (any(layers[base + j].chi_e != vec2<f32>(0.0, 0.0))) {
            r.x = 1.0;
        }
        if (any(layers[base + j].chi_o != vec2<f32>(0.0, 0.0))) {
            r.y = 1.0;
        }
    }
    return r;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x + gid.y * params.row_pitch;
    if (t >= params.n_blocks) {
        return;
    }
    let blk = blocks[t];
    let n = params.n_layers;
    let base = blk.stack * n;
    let g0 = t * n * 6u;
    let s0 = t * n * 2u;
    for (var j = 0u; j < n * 6u; j = j + 1u) {
        grad[g0 + j] = 0.0;
    }
    let k0 = blk.k0;
    let k0sq = k0 * k0;
    for (var idx = blk.start; idx < blk.end; idx = idx + 1u) {
        let p = points[idx];
        let half_q = p.x * 0.5;
        let clamped = abs(half_q) > k0;
        let kz = min(max(half_q, -k0), k0);
        let kzv2 = kz * kz;

        // Bottom-up recursion; scratch row i holds the amplitudes entering
        // interface i (between rows i - 1 and i) from below.
        var lb = layers[base + n - 1u];
        var mb = modes(lb, kzv2, k0sq);
        var x_s = ZERO;
        var x_p = ZERO;
        for (var i = n - 1u; i >= 1u; i = i - 1u) {
            let la = layers[base + i - 1u];
            let ma = modes(la, kzv2, k0sq);
            let f = fresnel(la, ma, lb, mb, k0sq);
            scratch[s0 + 2u * i] = x_s;
            scratch[s0 + 2u * i + 1u] = x_p;
            var u_s = ZERO;
            var u_p = ZERO;
            if (i + 1u < n) {
                let d2 = 2.0 * lb.thickness;
                u_s = cmul(x_s, phase(mb.k_o, d2));
                u_p = cmul(x_p, phase(mb.k_e, d2));
            }
            x_s = cdiv(f.r_s + u_s, ONE + cmul(f.r_s, u_s));
            x_p = cdiv(f.r_p + u_p, ONE + cmul(f.r_p, u_p));
            lb = la;
            mb = ma;
        }
        var r_pp = dot(x_p, x_p);
        var r_ss = dot(x_s, x_s);
        // mb holds the fronting's modes here. With kz = 0 there, R is
        // constant and the channel passes no gradient.
        let dead_p = dot(mb.k_e, mb.k_e) == 0.0;
        let dead_s = dot(mb.k_o, mb.k_o) == 0.0;
        if (dead_p) {
            r_pp = grazing(base, n).x;
        }
        if (dead_s) {
            r_ss = grazing(base, n).y;
        }
        if (dead_p && dead_s) {
            point_out[idx] = vec4<f32>(r_pp, r_ss, 0.0, 0.0);
            continue;
        }
        var xb_s = ZERO;
        if (!(dead_s || r_ss > 1.0)) {
            xb_s = conj(x_s) * p.z;
        }
        var xb_p = ZERO;
        if (!(dead_p || r_pp > 1.0)) {
            xb_p = conj(x_p) * p.y;
        }

        // Top-down adjoint; row i - 1 is finished once interface i is done.
        var la = layers[base];
        var ma = modes(la, kzv2, k0sq);
        var aa = adj_zero();
        var kzv2_bar = ZERO;
        for (var i = 1u; i < n; i = i + 1u) {
            let lbb = layers[base + i];
            let mbb = modes(lbb, kzv2, k0sq);
            var ab = adj_zero();
            let f = fresnel(la, ma, lbb, mbb, k0sq);
            var d2 = 0.0;
            if (i + 1u < n) {
                d2 = 2.0 * lbb.thickness;
            }
            var ph_s = ZERO;
            var ph_p = ZERO;
            if (i + 1u < n) {
                ph_s = phase(mbb.k_o, d2);
                ph_p = phase(mbb.k_e, d2);
            }
            let u_s = cmul(scratch[s0 + 2u * i], ph_s);
            let u_p = cmul(scratch[s0 + 2u * i + 1u], ph_p);
            let den_s = ONE + cmul(f.r_s, u_s);
            let den_p = ONE + cmul(f.r_p, u_p);
            let in_s = cdiv(xb_s, cmul(den_s, den_s));
            let ip = cdiv(xb_p, cmul(den_p, den_p));
            let rb_s = cmul(in_s, ONE - cmul(u_s, u_s));
            let ub_s = cmul(in_s, ONE - cmul(f.r_s, f.r_s));
            let rb_p = cmul(ip, ONE - cmul(u_p, u_p));
            let ub_p = cmul(ip, ONE - cmul(f.r_p, f.r_p));
            // Phase through row i: d(u)/d(k) = u 2 i d, d(u)/d(d) = u 2 i k.
            let t_s = cmul(ub_s, u_s);
            let t_p = cmul(ub_p, u_p);
            let i_two_d = vec2<f32>(0.0, d2);
            ab.k_o += cmul(t_s, i_two_d);
            ab.k_e += cmul(t_p, i_two_d);
            let gi = g0 + 6u * i;
            if (i + 1u < n) {
                grad[gi + 4u] += -4.0 * (cmul(t_s, mbb.k_o).y + cmul(t_p, mbb.k_e).y);
            }
            xb_s = cmul(ub_s, ph_s);
            xb_p = cmul(ub_p, ph_p);
            // r_s = (chi_o[a] - chi_o[b]) c_s.
            let s2 = -2.0 * lbb.sigma * lbb.sigma;
            let two_over_s = cdiv(vec2<f32>(2.0, 0.0), f.s);
            let rbc = cmul(rb_s, f.c_s);
            aa.chi_o += rbc;
            ab.chi_o -= rbc;
            let rr = cmul(rb_s, f.r_s);
            aa.k_o += cmul(rr, mbb.k_o * s2 - two_over_s);
            ab.k_o += cmul(rr, ma.k_o * s2 - two_over_s);
            // r_p = num c_p.
            let nb = cmul(rb_p, f.c_p);
            aa.chi_e += nb * k0sq;
            ab.chi_e -= nb * k0sq;
            aa.x_e += cmul(nb, mbb.pi);
            ab.x_e -= cmul(nb, ma.pi);
            let rp = cmul(rb_p, f.r_p);
            aa.pi -= cmul(nb, mbb.x_e) + cdiv(rp, ONE + ma.pi);
            ab.pi += cmul(nb, ma.x_e) - cdiv(rp, ONE + mbb.pi);
            let two_over_z = cdiv(vec2<f32>(2.0, 0.0), f.z);
            aa.z -= cmul(rp, two_over_z);
            ab.z -= cmul(rp, two_over_z);
            aa.k_e += cmul(rp, mbb.k_e) * s2;
            ab.k_e += cmul(rp, ma.k_e) * s2;
            grad[gi + 5u] += -8.0 * lbb.sigma
                * (cmul(rr, cmul(ma.k_o, mbb.k_o)).x + cmul(rp, cmul(ma.k_e, mbb.k_e)).x);
            kzv2_bar += finish(la, ma, aa, k0sq, g0 + 6u * (i - 1u));
            la = lbb;
            ma = mbb;
            aa = ab;
        }
        kzv2_bar += finish(la, ma, aa, k0sq, g0 + 6u * (n - 1u));
        var dq = 0.0;
        if (!clamped) {
            dq = 2.0 * kzv2_bar.x * kz;
        }
        point_out[idx] = vec4<f32>(min(r_pp, 1.0), min(r_ss, 1.0), dq, 0.0);
    }
}
