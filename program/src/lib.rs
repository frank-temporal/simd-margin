#![no_std]

use core::mem::{size_of, MaybeUninit};

use pinocchio::error::ProgramError;
use pinocchio::{AccountView, Address, ProgramResult};
use svm_intrinsics::*;

pinocchio::program_entrypoint!(process_instruction);
pinocchio::nostd_panic_handler!();

const MAGIC_LISTING: u32 = 0x534C_5354; // "SLST"
const MAGIC_MARKET: u32 = 0x534D_4B54; // "SMKT"
const MAGIC_PORTFOLIO: u32 = 0x5350_464F; // "SPFO"

const MAX_EXPIRIES: usize = 8;
const MAX_SCENARIOS: usize = 65; // slot 0 = live MTM base cell, 1..=64 = stress scenarios
const MAX_ACTIVE_BLOCKS: usize = 64; // up to 512 strikes (1,024 call+put legs) per portfolio
const VOL_STATES: usize = 3;

const ONE_Q30: i64 = 1 << 30;
const DEG: usize = 6;
const CDF_E: u32 = 4;

// Range gate for the fast 64-bit split multiply path (|qF|, |qK| < 2^52 ~= $4.5B/strike).
// Any block with a lane exceeding this falls back cleanly to exact 128-bit arithmetic.
const FAST_LIM: u128 = 1u128 << 52;

// Degree-6 minimax polynomial for normal CDF on 16 half-unit segments [0, 8), scaled by 2^(30 + E).
#[repr(C, align(64))]
struct CdfTable([[i64; 16]; 7]);

static CDF_T: CdfTable = CdfTable([
    [
        10285696355, 13286440917, 15364819893, 16491658109, 16969854343, 17128677241, 17169955969,
        17178350187, 17179685557, 17179851711, 17179867877, 17179869107, 17179869180, 17179869184,
        17179869184, 17179869184,
    ],
    [
        6642907238, 5173501845, 3137887764, 1482233137, 545282947, 156226132, 34858773, 6057561,
        819808, 86409, 7093, 453, 23, 1, 0, 0,
    ],
    [
        -830363351, -1940063000, -1961179650, -1296954002, -613443465, -214811022, -56645506,
        -11357902, -1742077, -205216, -18618, -1304, -71, -3, 0, 0,
    ],
    [
        -1037899658, -377254310, 294129466, 509506602, 369217361, 170883006, 55557051, 13186027,
        2330305, 310235, 31347, 2416, 143, 6, 0, 0,
    ],
    [
        203252322, 394058216, 234936749, -6744419, -105433682, -81675812, -35700020, -10470573,
        -2186422, -334436, -38084, -3262, -212, -10, 0, 0,
    ],
    [
        143776861, -1889617, -101337458, -73711858, -8424893, 18950438, 14843100, 5931167,
        1540987, 280403, 36986, 3605, 263, 14, 1, 0,
    ],
    [
        -32725428, -51679212, -10016651, 22164346, 16972508, 2140664, -3245761, -2275464,
        -785139, -173540, -26602, -2934, -238, -14, -1, 0,
    ],
]);

#[repr(C, align(64))]
struct VecConsts {
    m20: [i64; 8],
    x8: [i64; 8],
    m29: [i64; 8],
    h28: [i64; 8],
    rnd: [i64; 8],
    one: [i64; 8],
}

static VCONST: VecConsts = VecConsts {
    m20: [(1 << 20) - 1; 8],
    x8: [(8 << 30) - 1; 8],
    m29: [(1 << 29) - 1; 8],
    h28: [1 << 28; 8],
    rnd: [1 << (CDF_E - 1); 8],
    one: [ONE_Q30; 8],
};

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct LaneBuf([i64; 8]);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ListingHeader {
    pub magic: u32,
    pub n_expiries: u32,
    pub n_blocks: u32,
    pub _pad: u32,
    pub expiry_block_start: [u32; MAX_EXPIRIES],
    pub expiry_block_count: [u32; MAX_EXPIRIES],
}

// Index-independent SoA 8-strike block (derived from expiry SVI surface on refresh).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct StrikeBlock {
    pub strike_e6: [i64; 8],
    // base_v = s_v^2 / 2 - ln(K_e6) at 2^30, so ln(F_c/K) + s_v^2/2 = ln(F_c) + base_v
    pub base_q30: [[i64; 8]; VOL_STATES],
    // inv_s_v = round(2^60 / s_v_q30) at 2^30
    pub inv_s_q30: [[i64; 8]; VOL_STATES],
    // s_v = total vol at 2^30
    pub s_q30: [[i64; 8]; VOL_STATES],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ScenarioDef {
    pub r_q30: i64, // spot multiplier at 2^30 (slot 0 = ONE_Q30)
    pub ln_r_q30: i64, // ln(r) at 2^30 (slot 0 = 0)
    pub tail_weight_ppm: u32,
    pub vol_state: u8, // 0 = base, 1 = vol_up, 2 = vol_down
    pub is_tail: u8, // 0 = regular, 1 = damped tail
    pub _pad: [u8; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MarketGrid {
    pub magic: u32,
    pub n_expiries: u32,
    pub n_scenarios: u32, // stress scenarios (total cells = n_scenarios + 1 incl. base cell 0)
    pub naked_floor_bps: u32,
    pub gross_floor_bps: u32,
    pub opt_haircut_bps: u32,
    pub mu_ppm: u32,
    pub _pad: u32,
    pub spot_e6: i64,
    pub fwd_e6: [i64; MAX_EXPIRIES],
    pub scenarios: [ScenarioDef; MAX_SCENARIOS],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PortfolioHeader {
    pub magic: u32,
    pub n_blocks: u32,
    pub cash_e6: i64,
    pub spot_delta_e6: i64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct PosBlock {
    pub q_call_e6: [i64; 8],
    pub q_put_e6: [i64; 8],
    pub expiry_id: u32,
    pub block_id: u32,
    pub _pad: [u64; 7],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MarginResult {
    pub equity_e6: i64,
    pub mtm_e6: i64,
    pub regular_loss_e6: i64,
    pub tail_loss_e6: i64,
    pub im_e6: i64,
    pub mm_e6: i64,
    pub h_opt_e6: i64,
    pub flags: u8,
    pub _pad: [u8; 7],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct PreparedBlock {
    qf_hi: [i64; 8],
    qf_lo: [i64; 8],
    qk_hi: [i64; 8],
    qk_lo: [i64; 8],
    ln_f: i64,
    fwd_e6: i64,
    block_idx: u32,
    pos_idx: u32,
    wide: u8,
    _pad: [u8; 39],
}

#[repr(C, align(64))]
struct HeapScratch {
    prep: [PreparedBlock; MAX_ACTIVE_BLOCKS],
    opt_val_cell: [i128; MAX_SCENARIOS],
}

#[inline(always)]
fn scratch() -> &'static mut HeapScratch {
    // sBPF default heap starts at 0x300000000 (32 KiB). HeapScratch is ~21.5 KiB.
    const HEAP_START: usize = 0x300000000;
    let p = core::hint::black_box(HEAP_START);
    unsafe { &mut *(p as *mut HeapScratch) }
}

#[inline(always)]
fn mul_i64_wide(a: i64, b: i64) -> i128 {
    let a_hi = a >> 32;
    let a_lo = (a as u64) & 0xFFFF_FFFF;
    let b_hi = b >> 32;
    let b_lo = (b as u64) & 0xFFFF_FFFF;
    let ll = a_lo.wrapping_mul(b_lo);
    let hl = a_hi.wrapping_mul(b_lo as i64);
    let lh = (a_lo as i64).wrapping_mul(b_hi);
    let hh = a_hi.wrapping_mul(b_hi);
    let c0 = ll & 0xFFFF_FFFF;
    let c1 = (ll >> 32)
        .wrapping_add((hl as u64) & 0xFFFF_FFFF)
        .wrapping_add((lh as u64) & 0xFFFF_FFFF);
    let c2 = hh.wrapping_add(hl >> 32).wrapping_add(lh >> 32);
    ((c2 as i128) << 64)
        .wrapping_add((c1 as u128 as i128) << 32)
        .wrapping_add(c0 as u128 as i128)
}

#[inline(always)]
fn mul_u64_wide(a: u64, b: u64) -> u128 {
    let a_hi = a >> 32;
    let a_lo = a & 0xFFFF_FFFF;
    let b_hi = b >> 32;
    let b_lo = b & 0xFFFF_FFFF;
    let ll = a_lo * b_lo;
    let hl = a_hi * b_lo;
    let lh = a_lo * b_hi;
    let hh = a_hi * b_hi;
    let mid = (ll >> 32) + (hl & 0xFFFF_FFFF) + (lh & 0xFFFF_FFFF);
    let hi = hh + (hl >> 32) + (lh >> 32) + (mid >> 32);
    ((hi as u128) << 64) | ((mid & 0xFFFF_FFFF) << 32) as u128 | (ll & 0xFFFF_FFFF) as u128
}

#[inline(always)]
fn mul_i128_i64_checked(a: i128, b: i64) -> Result<i128, ProgramError> {
    let neg = (a < 0) ^ (b < 0);
    let ua = a.unsigned_abs();
    let ub = b.unsigned_abs();
    let a_lo = ua as u64;
    let a_hi = (ua >> 64) as u64;
    let p_lo = mul_u64_wide(a_lo, ub);
    let p_hi = mul_u64_wide(a_hi, ub);
    if (p_hi >> 64) != 0 {
        return Err(ProgramError::ArithmeticOverflow);
    }
    let mag = p_lo
        .checked_add(p_hi << 64)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    if neg {
        if mag > (i128::MAX as u128) + 1 {
            return Err(ProgramError::ArithmeticOverflow);
        }
        Ok((0u128.wrapping_sub(mag)) as i128)
    } else {
        if mag > i128::MAX as u128 {
            return Err(ProgramError::ArithmeticOverflow);
        }
        Ok(mag as i128)
    }
}

#[inline(always)]
fn mul_u128_u64_checked(a: u128, b: u64) -> Result<u128, ProgramError> {
    let a_lo = a as u64;
    let a_hi = (a >> 64) as u64;
    let p_lo = mul_u64_wide(a_lo, b);
    let p_hi = mul_u64_wide(a_hi, b);
    if (p_hi >> 64) != 0 {
        return Err(ProgramError::ArithmeticOverflow);
    }
    p_lo.checked_add(p_hi << 64)
        .ok_or(ProgramError::ArithmeticOverflow)
}

#[inline(always)]
fn divmod_1e6_u128(u: u128) -> (u128, u64) {
    const D: u64 = 15_625;
    const Q64: u64 = 1_180_591_620_717_411;
    const R64: u64 = 4_741;
    let low6 = (u as u64) & 63;
    let v = u >> 6;
    let hi = (v >> 64) as u64;
    let lo = v as u64;
    let q_hi = hi / D;
    let r_hi = hi - q_hi * D;
    let q_lo = lo / D;
    let r_lo = lo - q_lo * D;
    let carry = r_hi * R64 + r_lo;
    let q_c = carry / D;
    let r_v = carry - q_c * D;
    let q_low_sum = (r_hi * Q64) as u128 + (q_lo as u128) + (q_c as u128);
    let q = ((q_hi as u128) << 64) + q_low_sum;
    let rem = (r_v << 6) | low6;
    (q, rem)
}

#[inline(always)]
fn divmod_1e4_u128(u: u128) -> (u128, u64) {
    const D: u64 = 625;
    const Q64: u64 = 29_514_790_517_935_282;
    const R64: u64 = 366;
    let low4 = (u as u64) & 15;
    let v = u >> 4;
    let hi = (v >> 64) as u64;
    let lo = v as u64;
    let q_hi = hi / D;
    let r_hi = hi - q_hi * D;
    let q_lo = lo / D;
    let r_lo = lo - q_lo * D;
    let carry = r_hi * R64 + r_lo;
    let q_c = carry / D;
    let r_v = carry - q_c * D;
    let q_low_sum = (r_hi * Q64) as u128 + (q_lo as u128) + (q_c as u128);
    let q = ((q_hi as u128) << 64) + q_low_sum;
    let rem = (r_v << 4) | low4;
    (q, rem)
}

#[inline(always)]
fn floor_div_1e6_i128(x: i128) -> Result<i128, ProgramError> {
    if x >= 0 {
        let (q, _) = divmod_1e6_u128(x as u128);
        Ok(q as i128)
    } else {
        let (q, r) = divmod_1e6_u128(x.unsigned_abs());
        let mag = q + u128::from(r != 0);
        if mag > (i128::MAX as u128) + 1 {
            return Err(ProgramError::ArithmeticOverflow);
        }
        Ok((0u128.wrapping_sub(mag)) as i128)
    }
}

#[inline(always)]
fn ceil_div_1e6_u128_i64(x: u128) -> Result<i64, ProgramError> {
    let (q, r) = divmod_1e6_u128(x);
    let v = q + u128::from(r != 0);
    if v > i64::MAX as u128 {
        return Err(ProgramError::ArithmeticOverflow);
    }
    Ok(v as i64)
}

#[inline(always)]
fn ceil_div_1e4_u128_i64(x: u128) -> Result<i64, ProgramError> {
    let (q, r) = divmod_1e4_u128(x);
    let v = q + u128::from(r != 0);
    if v > i64::MAX as u128 {
        return Err(ProgramError::ArithmeticOverflow);
    }
    Ok(v as i64)
}

#[inline(always)]
fn ceil_div_1e10_u128_i64(x: u128) -> Result<i64, ProgramError> {
    let (q1, r1) = divmod_1e6_u128(x);
    let (q2, r2) = divmod_1e4_u128(q1);
    let v = q2 + u128::from(r1 != 0 || r2 != 0);
    if v > i64::MAX as u128 {
        return Err(ProgramError::ArithmeticOverflow);
    }
    Ok(v as i64)
}

#[inline(always)]
fn i128_to_i64(x: i128) -> Result<i64, ProgramError> {
    if x < i64::MIN as i128 || x > i64::MAX as i128 {
        return Err(ProgramError::ArithmeticOverflow);
    }
    Ok(x as i64)
}

// Fixed-point ln(n) at 2^30 for positive u64 n. Native u64 arithmetic only (0 __udivti3).
#[inline(never)]
fn ln_u64_q30(n: u64) -> Result<i64, ProgramError> {
    if n == 0 {
        return Err(ProgramError::InvalidAccountData);
    }
    let lz = n.leading_zeros();
    let mut k = (63 - lz) as i64;
    let m64 = n << lz;
    let mut r_q32 = m64 >> 31;
    const SQRT2_Q32: u64 = 6_074_001_000;
    const ONE_Q32: u64 = 1u64 << 32;
    if r_q32 >= SQRT2_Q32 {
        r_q32 >>= 1;
        k += 1;
    }
    let neg = r_q32 < ONE_Q32;
    let diff = if neg { ONE_Q32 - r_q32 } else { r_q32 - ONE_Q32 };
    let u = ((diff << 30) / (r_q32 + ONE_Q32)) as i64;
    let u2 = ((u as u64 * u as u64) >> 30) as i64;
    let u3 = ((u as u64 * u2 as u64) >> 30) as i64;
    let u5 = ((u3 as u64 * u2 as u64) >> 30) as i64;
    let u7 = ((u5 as u64 * u2 as u64) >> 30) as i64;
    let u9 = ((u7 as u64 * u2 as u64) >> 30) as i64;
    let mut series = 2 * (u + u3 / 3 + u5 / 5 + u7 / 7 + u9 / 9);
    if neg {
        series = -series;
    }
    const LN2_Q62: i64 = 3_196_577_165_201_438_103;
    let k_ln2 = ((mul_i64_wide(k, LN2_Q62) + (1i128 << 31)) >> 32) as i64;
    Ok(k_ln2 + series)
}

#[inline(always)]
fn mul_d1_scalar(x: i64, inv: i64) -> i64 {
    let hi = ((x >> 20).wrapping_mul(inv)) >> 10;
    let lo = (((x as u64 & 0xF_FFFF).wrapping_mul(inv as u64)) >> 30) as i64;
    hi.wrapping_add(lo)
}

#[inline(always)]
fn cdf_scalar(d: i64) -> i64 {
    let neg = d < 0;
    let abs_d = d.unsigned_abs();
    let x = if abs_d > ((8u64 << 30) - 1) {
        (8u64 << 30) - 1
    } else {
        abs_d
    };
    let j = (x >> 29) as usize;
    let u = ((x & ((1u64 << 29) - 1)) as i64) - (1i64 << 28);
    let mut p = CDF_T.0[DEG][j];
    let mut i = DEG;
    while i > 0 {
        i -= 1;
        p = CDF_T.0[i][j].wrapping_add(p.wrapping_mul(u) >> 30);
    }
    let n = (p + (1i64 << (CDF_E - 1))) >> CDF_E;
    if neg { ONE_Q30 - n } else { n }
}

// Rare exact 128-bit fallback for blocks with any strike exceeding FAST_LIM (~$4.5B/strike).
#[inline(never)]
fn eval_wide_block(
    sb: &StrikeBlock,
    pos: &PosBlock,
    fwd_e6: i64,
    ln_f_c: i64,
    vol_state: usize,
) -> Result<(i128, i128), ProgramError> {
    let base = &sb.base_q30[vol_state];
    let inv_s = &sb.inv_s_q30[vol_state];
    let s_vec = &sb.s_q30[vol_state];
    let mut a_sum: i128 = 0;
    let mut b_sum: i128 = 0;
    for lane in 0..8 {
        let q_merged = (pos.q_call_e6[lane] as i128) + (pos.q_put_e6[lane] as i128);
        if q_merged == 0 {
            continue;
        }
        let d1 = mul_d1_scalar(ln_f_c.wrapping_add(base[lane]), inv_s[lane]);
        let d2 = d1.wrapping_sub(s_vec[lane]);
        let n1 = cdf_scalar(d1);
        let n2 = cdf_scalar(d2);
        let qf = floor_div_1e6_i128(mul_i128_i64_checked(q_merged, fwd_e6)?)?;
        let qk = floor_div_1e6_i128(mul_i128_i64_checked(q_merged, sb.strike_e6[lane])?)?;
        a_sum = a_sum
            .checked_add(mul_i128_i64_checked(qf, n1)? >> 30)
            .ok_or(ProgramError::ArithmeticOverflow)?;
        b_sum = b_sum
            .checked_add(mul_i128_i64_checked(qk, n2)? >> 30)
            .ok_or(ProgramError::ArithmeticOverflow)?;
    }
    Ok((a_sum, b_sum))
}

#[inline(always)]
fn sum8_i64(buf: &[i64; 8]) -> i64 {
    buf[0]
        .wrapping_add(buf[1])
        .wrapping_add(buf[2])
        .wrapping_add(buf[3])
        .wrapping_add(buf[4])
        .wrapping_add(buf[5])
        .wrapping_add(buf[6])
        .wrapping_add(buf[7])
}

#[inline(never)]
fn eval_cell_scalar(
    blocks: &[StrikeBlock],
    pos_blocks: &[PosBlock],
    prep: &[PreparedBlock],
    ln_r_c: i64,
    vol_state: usize,
) -> Result<(i128, i128), ProgramError> {
    let mut a_hi_sum: i64 = 0;
    let mut a_lo_sum: i64 = 0;
    let mut b_hi_sum: i64 = 0;
    let mut b_lo_sum: i64 = 0;
    let mut a_wide: i128 = 0;
    let mut b_wide: i128 = 0;

    for pb in prep {
        let sb = unsafe { blocks.get_unchecked(pb.block_idx as usize) };
        let ln_f_c = pb.ln_f.wrapping_add(ln_r_c);
        if pb.wide == 0 {
            let base = &sb.base_q30[vol_state];
            let inv_s = &sb.inv_s_q30[vol_state];
            let s_vec = &sb.s_q30[vol_state];
            for lane in 0..8 {
                let d1 = mul_d1_scalar(ln_f_c.wrapping_add(base[lane]), inv_s[lane]);
                let d2 = d1.wrapping_sub(s_vec[lane]);
                let n1 = cdf_scalar(d1);
                let n2 = cdf_scalar(d2);
                a_hi_sum = a_hi_sum.wrapping_add(pb.qf_hi[lane].wrapping_mul(n1));
                a_lo_sum = a_lo_sum
                    .wrapping_add(((pb.qf_lo[lane] as u64).wrapping_mul(n1 as u64) >> 30) as i64);
                b_hi_sum = b_hi_sum.wrapping_add(pb.qk_hi[lane].wrapping_mul(n2));
                b_lo_sum = b_lo_sum
                    .wrapping_add(((pb.qk_lo[lane] as u64).wrapping_mul(n2 as u64) >> 30) as i64);
            }
        } else {
            let pos = unsafe { pos_blocks.get_unchecked(pb.pos_idx as usize) };
            let (wa, wb) = eval_wide_block(sb, pos, pb.fwd_e6, ln_f_c, vol_state)?;
            a_wide = a_wide
                .checked_add(wa)
                .ok_or(ProgramError::ArithmeticOverflow)?;
            b_wide = b_wide
                .checked_add(wb)
                .ok_or(ProgramError::ArithmeticOverflow)?;
        }
    }

    let a_tot = ((a_hi_sum as i128) << 2) + (a_lo_sum as i128) + a_wide;
    let b_tot = ((b_hi_sum as i128) << 2) + (b_lo_sum as i128) + b_wide;
    Ok((a_tot, b_tot))
}

#[inline(always)]
unsafe fn ld_v(p: *const i64) -> __svm512i {
    _svm512_loadu_si512(p as *const u8)
}

#[inline(always)]
unsafe fn st_v(p: *mut i64, v: __svm512i) {
    _svm512_storeu_si512(p as *mut u8, v);
}

#[inline(always)]
unsafe fn mul_d1_simd(x: __svm512i, inv: __svm512i) -> __svm512i {
    let m20 = ld_v(VCONST.m20.as_ptr());
    let hi = _svm512_srai_epi64::<10>(_svm512_mullo_epi64(_svm512_srai_epi64::<20>(x), inv));
    let lo = _svm512_srli_epi64::<30>(_svm512_mullo_epi64(_svm512_and_si512(x, m20), inv));
    _svm512_add_epi64(hi, lo)
}

#[inline(always)]
unsafe fn cdf2_simd(d1: __svm512i, d2: __svm512i) -> (__svm512i, __svm512i) {
    let s1 = _svm512_srai_epi64::<63>(d1);
    let s2 = _svm512_srai_epi64::<63>(d2);
    let x8 = ld_v(VCONST.x8.as_ptr());
    let x1 = _svm512_min_epu64(_svm512_abs_epi64(d1), x8);
    let x2 = _svm512_min_epu64(_svm512_abs_epi64(d2), x8);
    let j1 = _svm512_srli_epi64::<29>(x1);
    let j2 = _svm512_srli_epi64::<29>(x2);
    let m29 = ld_v(VCONST.m29.as_ptr());
    let h28 = ld_v(VCONST.h28.as_ptr());
    let u1 = _svm512_sub_epi64(_svm512_and_si512(x1, m29), h28);
    let u2 = _svm512_sub_epi64(_svm512_and_si512(x2, m29), h28);

    let t = CDF_T.0.as_ptr();
    let lo = ld_v((*t.add(DEG)).as_ptr());
    let hi = ld_v((*t.add(DEG)).as_ptr().add(8));
    let mut p1 = _svm512_permutex2var_epi64(lo, j1, hi);
    let mut p2 = _svm512_permutex2var_epi64(lo, j2, hi);

    let mut i = DEG;
    while i > 0 {
        i -= 1;
        let lo = ld_v((*t.add(i)).as_ptr());
        let hi = ld_v((*t.add(i)).as_ptr().add(8));
        let c1 = _svm512_permutex2var_epi64(lo, j1, hi);
        let c2 = _svm512_permutex2var_epi64(lo, j2, hi);
        p1 = _svm512_add_epi64(c1, _svm512_srai_epi64::<30>(_svm512_mullo_epi64(p1, u1)));
        p2 = _svm512_add_epi64(c2, _svm512_srai_epi64::<30>(_svm512_mullo_epi64(p2, u2)));
    }

    let rnd = ld_v(VCONST.rnd.as_ptr());
    let n1 = _svm512_srai_epi64::<CDF_E>(_svm512_add_epi64(p1, rnd));
    let n2 = _svm512_srai_epi64::<CDF_E>(_svm512_add_epi64(p2, rnd));
    let one = ld_v(VCONST.one.as_ptr());
    let r1 = _svm512_ternarylogic_epi64::<0xCA>(s1, _svm512_sub_epi64(one, n1), n1);
    let r2 = _svm512_ternarylogic_epi64::<0xCA>(s2, _svm512_sub_epi64(one, n2), n2);
    (r1, r2)
}

#[inline(never)]
fn eval_cell_simd(
    blocks: &[StrikeBlock],
    pos_blocks: &[PosBlock],
    prep: &[PreparedBlock],
    ln_r_c: i64,
    vol_state: usize,
) -> Result<(i128, i128), ProgramError> {
    let mut ln_f_slot: i64;
    let mut a_wide: i128 = 0;
    let mut b_wide: i128 = 0;
    let mut has_wide = false;

    let mut b_ahi = MaybeUninit::<LaneBuf>::uninit();
    let mut b_alo = MaybeUninit::<LaneBuf>::uninit();
    let mut b_bhi = MaybeUninit::<LaneBuf>::uninit();
    let mut b_blo = MaybeUninit::<LaneBuf>::uninit();

    unsafe {
        let mut acc_a_hi = _svm512_setzero_si512();
        let mut acc_a_lo = _svm512_setzero_si512();
        let mut acc_b_hi = _svm512_setzero_si512();
        let mut acc_b_lo = _svm512_setzero_si512();

        for pb in prep {
            if pb.wide != 0 {
                has_wide = true;
                continue;
            }
            let sb = blocks.get_unchecked(pb.block_idx as usize);
            ln_f_slot = pb.ln_f.wrapping_add(ln_r_c);
            let v_lnf = _svm512_loadbc_epi64(&ln_f_slot as *const i64);
            let v_base = ld_v(sb.base_q30[vol_state].as_ptr());
            let v_inv = ld_v(sb.inv_s_q30[vol_state].as_ptr());
            let v_s = ld_v(sb.s_q30[vol_state].as_ptr());
            let d1 = mul_d1_simd(_svm512_add_epi64(v_lnf, v_base), v_inv);
            let d2 = _svm512_sub_epi64(d1, v_s);
            let (n1, n2) = cdf2_simd(d1, d2);

            let qf_hi = ld_v(pb.qf_hi.as_ptr());
            let qf_lo = ld_v(pb.qf_lo.as_ptr());
            let qk_hi = ld_v(pb.qk_hi.as_ptr());
            let qk_lo = ld_v(pb.qk_lo.as_ptr());

            acc_a_hi = _svm512_add_epi64(acc_a_hi, _svm512_mullo_epi64(qf_hi, n1));
            acc_a_lo = _svm512_add_epi64(
                acc_a_lo,
                _svm512_srli_epi64::<30>(_svm512_mullo_epi64(qf_lo, n1)),
            );
            acc_b_hi = _svm512_add_epi64(acc_b_hi, _svm512_mullo_epi64(qk_hi, n2));
            acc_b_lo = _svm512_add_epi64(
                acc_b_lo,
                _svm512_srli_epi64::<30>(_svm512_mullo_epi64(qk_lo, n2)),
            );
        }

        st_v(b_ahi.as_mut_ptr() as *mut i64, acc_a_hi);
        st_v(b_alo.as_mut_ptr() as *mut i64, acc_a_lo);
        st_v(b_bhi.as_mut_ptr() as *mut i64, acc_b_hi);
        st_v(b_blo.as_mut_ptr() as *mut i64, acc_b_lo);
    }

    if has_wide {
        for pb in prep {
            if pb.wide != 0 {
                let sb = unsafe { blocks.get_unchecked(pb.block_idx as usize) };
                let pos = unsafe { pos_blocks.get_unchecked(pb.pos_idx as usize) };
                let ln_f_c = pb.ln_f.wrapping_add(ln_r_c);
                let (wa, wb) = eval_wide_block(sb, pos, pb.fwd_e6, ln_f_c, vol_state)?;
                a_wide = a_wide
                    .checked_add(wa)
                    .ok_or(ProgramError::ArithmeticOverflow)?;
                b_wide = b_wide
                    .checked_add(wb)
                    .ok_or(ProgramError::ArithmeticOverflow)?;
            }
        }
    }

    let a_hi_sum = sum8_i64(unsafe { &b_ahi.assume_init().0 });
    let a_lo_sum = sum8_i64(unsafe { &b_alo.assume_init().0 });
    let b_hi_sum = sum8_i64(unsafe { &b_bhi.assume_init().0 });
    let b_lo_sum = sum8_i64(unsafe { &b_blo.assume_init().0 });

    let a_tot = ((a_hi_sum as i128) << 2) + (a_lo_sum as i128) + a_wide;
    let b_tot = ((b_hi_sum as i128) << 2) + (b_lo_sum as i128) + b_wide;
    Ok((a_tot, b_tot))
}

fn parse_listing(data: &[u8]) -> Result<(&ListingHeader, &[StrikeBlock]), ProgramError> {
    let hdr_len = size_of::<ListingHeader>();
    if data.len() < hdr_len {
        return Err(ProgramError::AccountDataTooSmall);
    }
    let hdr = unsafe { &*(data.as_ptr() as *const ListingHeader) };
    if hdr.magic != MAGIC_LISTING {
        return Err(ProgramError::InvalidAccountData);
    }
    let n_exp = hdr.n_expiries as usize;
    let n_blk = hdr.n_blocks as usize;
    if n_exp == 0 || n_exp > MAX_EXPIRIES || n_blk == 0 {
        return Err(ProgramError::InvalidAccountData);
    }
    for e in 0..n_exp {
        let end = (hdr.expiry_block_start[e] as usize)
            .checked_add(hdr.expiry_block_count[e] as usize)
            .ok_or(ProgramError::InvalidAccountData)?;
        if end > n_blk {
            return Err(ProgramError::InvalidAccountData);
        }
    }
    let blocks_off = (hdr_len + 63) & !63;
    let blocks_bytes = n_blk
        .checked_mul(size_of::<StrikeBlock>())
        .ok_or(ProgramError::InvalidAccountData)?;
    if data.len() < blocks_off + blocks_bytes {
        return Err(ProgramError::AccountDataTooSmall);
    }
    let blocks = unsafe {
        core::slice::from_raw_parts(data.as_ptr().add(blocks_off) as *const StrikeBlock, n_blk)
    };
    Ok((hdr, blocks))
}

fn parse_market(data: &[u8], n_expiries: usize) -> Result<&MarketGrid, ProgramError> {
    if data.len() < size_of::<MarketGrid>() {
        return Err(ProgramError::AccountDataTooSmall);
    }
    let mkt = unsafe { &*(data.as_ptr() as *const MarketGrid) };
    if mkt.magic != MAGIC_MARKET
        || (mkt.n_expiries as usize) != n_expiries
        || mkt.n_scenarios == 0
        || (mkt.n_scenarios as usize) >= MAX_SCENARIOS
        || mkt.spot_e6 <= 0
    {
        return Err(ProgramError::InvalidAccountData);
    }
    for e in 0..n_expiries {
        if mkt.fwd_e6[e] <= 0 {
            return Err(ProgramError::InvalidAccountData);
        }
    }
    let total_cells = (mkt.n_scenarios as usize) + 1;
    for c in 0..total_cells {
        if (mkt.scenarios[c].vol_state as usize) >= VOL_STATES || mkt.scenarios[c].r_q30 <= 0 {
            return Err(ProgramError::InvalidAccountData);
        }
    }
    Ok(mkt)
}

fn parse_portfolio<'a>(
    data: &'a [u8],
    listing: &ListingHeader,
) -> Result<(&'a PortfolioHeader, &'a [PosBlock]), ProgramError> {
    let hdr_len = size_of::<PortfolioHeader>();
    if data.len() < hdr_len {
        return Err(ProgramError::AccountDataTooSmall);
    }
    let hdr = unsafe { &*(data.as_ptr() as *const PortfolioHeader) };
    if hdr.magic != MAGIC_PORTFOLIO || (hdr.n_blocks as usize) > MAX_ACTIVE_BLOCKS {
        return Err(ProgramError::InvalidAccountData);
    }
    let blocks_off = (hdr_len + 63) & !63;
    let n_blk = hdr.n_blocks as usize;
    let total = blocks_off + n_blk * size_of::<PosBlock>();
    if data.len() < total {
        return Err(ProgramError::AccountDataTooSmall);
    }
    let pos_blocks = unsafe {
        core::slice::from_raw_parts(data.as_ptr().add(blocks_off) as *const PosBlock, n_blk)
    };
    for pb in pos_blocks {
        let e = pb.expiry_id as usize;
        if e >= listing.n_expiries as usize {
            return Err(ProgramError::InvalidAccountData);
        }
        if pb.block_id >= listing.expiry_block_count[e] {
            return Err(ProgramError::InvalidAccountData);
        }
    }
    Ok((hdr, pos_blocks))
}

#[inline(never)]
fn evaluate_margin(
    listing: &ListingHeader,
    blocks: &[StrikeBlock],
    mkt: &MarketGrid,
    pf_hdr: &PortfolioHeader,
    pos_blocks: &[PosBlock],
    use_simd: bool,
) -> Result<MarginResult, ProgramError> {
    let n_exp = listing.n_expiries as usize;
    let n_scens = mkt.n_scenarios as usize;
    let total_cells = n_scens + 1;

    let sc = scratch();
    for c in 0..total_cells {
        sc.opt_val_cell[c] = 0;
    }

    let mut exp_counts = [0usize; MAX_EXPIRIES];
    for pb in pos_blocks {
        exp_counts[pb.expiry_id as usize] += 1;
    }
    let mut exp_starts = [0usize; MAX_EXPIRIES];
    let mut cursor = 0usize;
    for e in 0..n_exp {
        exp_starts[e] = cursor;
        cursor += exp_counts[e];
    }
    let mut exp_fill = exp_starts;

    let mut ln_f_exp = [0i64; MAX_EXPIRIES];
    for e in 0..n_exp {
        if exp_counts[e] > 0 {
            ln_f_exp[e] = ln_u64_q30(mkt.fwd_e6[e] as u64)?;
        }
    }

    let mut put_f_exp = [0i128; MAX_EXPIRIES];
    let mut put_k_exp = [0i128; MAX_EXPIRIES];
    let mut short_qty_e6: u128 = 0;
    let mut gross_qty_e6: u128 = 0;

    for (pos_idx, pb) in pos_blocks.iter().enumerate() {
        let e = pb.expiry_id as usize;
        let blk_idx = (listing.expiry_block_start[e] + pb.block_id) as usize;
        let sb = &blocks[blk_idx];
        let fwd_e6 = mkt.fwd_e6[e];

        let dst = exp_fill[e];
        exp_fill[e] = dst + 1;
        let out_pb = &mut sc.prep[dst];
        out_pb.ln_f = ln_f_exp[e];
        out_pb.fwd_e6 = fwd_e6;
        out_pb.block_idx = blk_idx as u32;
        out_pb.pos_idx = pos_idx as u32;
        out_pb.wide = 0;

        let mut exp_put_q_sum: i128 = 0;
        let mut exp_put_k_raw: i128 = 0;

        for lane in 0..8 {
            let qc = pb.q_call_e6[lane];
            let qp = pb.q_put_e6[lane];
            if qc == 0 && qp == 0 {
                out_pb.qf_hi[lane] = 0;
                out_pb.qf_lo[lane] = 0;
                out_pb.qk_hi[lane] = 0;
                out_pb.qk_lo[lane] = 0;
                continue;
            }
            let abs_c = qc.unsigned_abs() as u128;
            let abs_p = qp.unsigned_abs() as u128;
            gross_qty_e6 = gross_qty_e6
                .checked_add(abs_c + abs_p)
                .ok_or(ProgramError::ArithmeticOverflow)?;
            if qc < 0 {
                short_qty_e6 = short_qty_e6
                    .checked_add(abs_c)
                    .ok_or(ProgramError::ArithmeticOverflow)?;
            }
            if qp < 0 {
                short_qty_e6 = short_qty_e6
                    .checked_add(abs_p)
                    .ok_or(ProgramError::ArithmeticOverflow)?;
            }

            // Put-call parity merge: qc*C + qp*P = (qc + qp)*C - qp*(F - K)
            let q_merged = (qc as i128) + (qp as i128);
            let k_e6 = sb.strike_e6[lane];
            let qf_raw = mul_i128_i64_checked(q_merged, fwd_e6)?;
            let qk_raw = mul_i128_i64_checked(q_merged, k_e6)?;
            let qf_e6 = floor_div_1e6_i128(qf_raw)?;
            let qk_e6 = floor_div_1e6_i128(qk_raw)?;

            if qf_e6.unsigned_abs() >= FAST_LIM || qk_e6.unsigned_abs() >= FAST_LIM {
                out_pb.wide = 1;
            } else {
                let qf64 = qf_e6 as i64;
                let qk64 = qk_e6 as i64;
                out_pb.qf_hi[lane] = qf64 >> 32;
                out_pb.qf_lo[lane] = (qf64 as u64 & 0xFFFF_FFFF) as i64;
                out_pb.qk_hi[lane] = qk64 >> 32;
                out_pb.qk_lo[lane] = (qk64 as u64 & 0xFFFF_FFFF) as i64;
            }

            if qp != 0 {
                exp_put_q_sum += qp as i128;
                exp_put_k_raw = exp_put_k_raw
                    .checked_add(mul_i64_wide(qp, k_e6))
                    .ok_or(ProgramError::ArithmeticOverflow)?;
            }
        }

        if exp_put_q_sum != 0 {
            let pf_raw = mul_i128_i64_checked(exp_put_q_sum, fwd_e6)?;
            put_f_exp[e] = put_f_exp[e]
                .checked_add(floor_div_1e6_i128(pf_raw)?)
                .ok_or(ProgramError::ArithmeticOverflow)?;
            put_k_exp[e] = put_k_exp[e]
                .checked_add(floor_div_1e6_i128(exp_put_k_raw)?)
                .ok_or(ProgramError::ArithmeticOverflow)?;
        }
    }

    let mut pos_exp_mtm_sum: u128 = 0;
    let mut put_f_tot: i128 = 0;
    let mut put_k_tot: i128 = 0;

    // Cell 0 (live MTM base): evaluate per active expiry so H_opt = h_opt * sum_e max(0, V_opt(e, 0)).
    let sd0 = &mkt.scenarios[0];
    for e in 0..n_exp {
        let cnt = exp_counts[e];
        if cnt == 0 {
            continue;
        }
        let exp_slice = &sc.prep[exp_starts[e]..exp_starts[e] + cnt];
        let put_f = put_f_exp[e];
        let put_k = put_k_exp[e];
        put_f_tot = put_f_tot
            .checked_add(put_f)
            .ok_or(ProgramError::ArithmeticOverflow)?;
        put_k_tot = put_k_tot
            .checked_add(put_k)
            .ok_or(ProgramError::ArithmeticOverflow)?;

        let (a_sum, b_sum) = if use_simd {
            eval_cell_simd(blocks, pos_blocks, exp_slice, sd0.ln_r_q30, sd0.vol_state as usize)?
        } else {
            eval_cell_scalar(blocks, pos_blocks, exp_slice, sd0.ln_r_q30, sd0.vol_state as usize)?
        };
        let a_minus_pf = a_sum
            .checked_sub(put_f)
            .ok_or(ProgramError::ArithmeticOverflow)?;
        let scaled_a = mul_i128_i64_checked(a_minus_pf, sd0.r_q30)? >> 30;
        let v_exp_0 = scaled_a
            .checked_sub(b_sum)
            .and_then(|v| v.checked_add(put_k))
            .ok_or(ProgramError::ArithmeticOverflow)?;
        sc.opt_val_cell[0] = sc.opt_val_cell[0]
            .checked_add(v_exp_0)
            .ok_or(ProgramError::ArithmeticOverflow)?;
        if v_exp_0 > 0 {
            pos_exp_mtm_sum = pos_exp_mtm_sum
                .checked_add(v_exp_0 as u128)
                .ok_or(ProgramError::ArithmeticOverflow)?;
        }
    }

    // Stress scenarios c = 1..=n_scens: all expiries share r_c and vol_state, so evaluate all active
    // blocks in one pass per scenario (1 horizontal reduction + 1 r_c multiply per scenario).
    let all_prep = &sc.prep[..cursor];
    for c in 1..total_cells {
        let sd = &mkt.scenarios[c];
        let (a_sum, b_sum) = if use_simd {
            eval_cell_simd(blocks, pos_blocks, all_prep, sd.ln_r_q30, sd.vol_state as usize)?
        } else {
            eval_cell_scalar(blocks, pos_blocks, all_prep, sd.ln_r_q30, sd.vol_state as usize)?
        };
        let a_minus_pf = a_sum
            .checked_sub(put_f_tot)
            .ok_or(ProgramError::ArithmeticOverflow)?;
        let scaled_a = mul_i128_i64_checked(a_minus_pf, sd.r_q30)? >> 30;
        sc.opt_val_cell[c] = scaled_a
            .checked_sub(b_sum)
            .and_then(|v| v.checked_add(put_k_tot))
            .ok_or(ProgramError::ArithmeticOverflow)?;
    }

    let mtm_e6 = i128_to_i64(sc.opt_val_cell[0])?;
    let equity_e6 = pf_hdr
        .cash_e6
        .checked_add(mtm_e6)
        .ok_or(ProgramError::ArithmeticOverflow)?;

    let h_opt_num = mul_u128_u64_checked(pos_exp_mtm_sum, mkt.opt_haircut_bps as u64)?;
    let h_opt_e6 = ceil_div_1e4_u128_i64(h_opt_num)?;

    let mut regular_loss_e6: i64 = 0;
    let mut tail_loss_e6: i64 = 0;
    let spot_delta = pf_hdr.spot_delta_e6;

    for c in 1..total_cells {
        let sd = &mkt.scenarios[c];
        let opt_pnl = sc.opt_val_cell[c]
            .checked_sub(sc.opt_val_cell[0])
            .ok_or(ProgramError::ArithmeticOverflow)?;
        let lin_pnl = if spot_delta != 0 {
            mul_i64_wide(spot_delta, sd.r_q30 - ONE_Q30) >> 30
        } else {
            0
        };

        if sd.is_tail == 0 {
            let loss = i128_to_i64(
                opt_pnl
                    .checked_add(lin_pnl)
                    .and_then(|v| v.checked_neg())
                    .ok_or(ProgramError::ArithmeticOverflow)?,
            )?;
            if loss > regular_loss_e6 {
                regular_loss_e6 = loss;
            }
        } else {
            let damped_lin = if lin_pnl < 0 { lin_pnl } else { 0 };
            let raw_loss = opt_pnl
                .checked_add(damped_lin)
                .and_then(|v| v.checked_neg())
                .ok_or(ProgramError::ArithmeticOverflow)?;
            if raw_loss > 0 {
                let weighted = mul_u128_u64_checked(raw_loss as u128, sd.tail_weight_ppm as u64)?;
                let tl = ceil_div_1e6_u128_i64(weighted)?;
                if tl > tail_loss_e6 {
                    tail_loss_e6 = tl;
                }
            }
        }
    }

    let spot_u = mkt.spot_e6 as u64;
    let naked_num = mul_u128_u64_checked(
        mul_u128_u64_checked(short_qty_e6, spot_u)?,
        mkt.naked_floor_bps as u64,
    )?;
    let naked_floor_e6 = ceil_div_1e10_u128_i64(naked_num)?;

    let gross_num = mul_u128_u64_checked(
        mul_u128_u64_checked(gross_qty_e6, spot_u)?,
        mkt.gross_floor_bps as u64,
    )?;
    let gross_floor_e6 = ceil_div_1e10_u128_i64(gross_num)?;

    let mut req_e6 = regular_loss_e6;
    if tail_loss_e6 > req_e6 {
        req_e6 = tail_loss_e6;
    }
    if naked_floor_e6 > req_e6 {
        req_e6 = naked_floor_e6;
    }
    if gross_floor_e6 > req_e6 {
        req_e6 = gross_floor_e6;
    }

    let im_e6 = req_e6
        .checked_add(h_opt_e6)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    let mm_req = ceil_div_1e6_u128_i64(mul_u64_wide(req_e6 as u64, mkt.mu_ppm as u64))?;
    let mm_e6 = mm_req
        .checked_add(h_opt_e6)
        .ok_or(ProgramError::ArithmeticOverflow)?;

    let flags = ((equity_e6 >= im_e6) as u8) | (((equity_e6 >= mm_e6) as u8) << 1);
    Ok(MarginResult {
        equity_e6,
        mtm_e6,
        regular_loss_e6,
        tail_loss_e6,
        im_e6,
        mm_e6,
        h_opt_e6,
        flags,
        _pad: [0; 7],
    })
}

pub fn process_instruction(
    _program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    if data.len() < 2 || accounts.len() < 3 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let use_simd = match data[0] {
        0 => false,
        1 => true,
        _ => return Err(ProgramError::InvalidInstructionData),
    };
    let n_vals = data[1].max(1) as usize;

    let listing_data = accounts[0].try_borrow()?;
    let market_data = accounts[1].try_borrow()?;
    let pf_data = accounts[2].try_borrow()?;

    let (listing, blocks) = parse_listing(&listing_data)?;
    let mkt = parse_market(&market_data, listing.n_expiries as usize)?;
    let (pf_hdr, pos_blocks) = parse_portfolio(&pf_data, listing)?;

    let mut last = MarginResult {
        equity_e6: 0,
        mtm_e6: 0,
        regular_loss_e6: 0,
        tail_loss_e6: 0,
        im_e6: 0,
        mm_e6: 0,
        h_opt_e6: 0,
        flags: 0,
        _pad: [0; 7],
    };
    for _ in 0..n_vals {
        last = evaluate_margin(listing, blocks, mkt, pf_hdr, pos_blocks, use_simd)?;
    }

    let out_bytes = unsafe {
        core::slice::from_raw_parts(
            (&last as *const MarginResult) as *const u8,
            size_of::<MarginResult>(),
        )
    };
    pinocchio::cpi::set_return_data(out_bytes);
    Ok(())
}
