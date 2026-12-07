use std::mem::size_of;
use std::sync::atomic::Ordering;
use std::time::Instant;

use seashell::Seashell;
use solana_account::Account;
use solana_instruction::{AccountMeta, Instruction};
use solana_pubkey::Pubkey;

const MAGIC_LISTING: u32 = 0x534C_5354;
const MAGIC_MARKET: u32 = 0x534D_4B54;
const MAGIC_PORTFOLIO: u32 = 0x5350_464F;

const MAX_EXPIRIES: usize = 8;
const MAX_SCENARIOS: usize = 65;
const VOL_STATES: usize = 3;
const ONE_Q30: i64 = 1 << 30;
const DEG: usize = 6;
const CDF_E: u32 = 4;
const FAST_LIM: u128 = 1u128 << 52;
const TX_CU_LIMIT: u64 = 1_400_000;

static CDF_T: [[i64; 16]; 7] = [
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
];

#[repr(C)]
#[derive(Clone, Copy)]
struct ListingHeader {
    magic: u32,
    n_expiries: u32,
    n_blocks: u32,
    _pad: u32,
    expiry_block_start: [u32; MAX_EXPIRIES],
    expiry_block_count: [u32; MAX_EXPIRIES],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct StrikeBlock {
    strike_e6: [i64; 8],
    base_q30: [[i64; 8]; VOL_STATES],
    inv_s_q30: [[i64; 8]; VOL_STATES],
    s_q30: [[i64; 8]; VOL_STATES],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScenarioDef {
    r_q30: i64,
    ln_r_q30: i64,
    tail_weight_ppm: u32,
    vol_state: u8,
    is_tail: u8,
    _pad: [u8; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MarketGrid {
    magic: u32,
    n_expiries: u32,
    n_scenarios: u32,
    naked_floor_bps: u32,
    gross_floor_bps: u32,
    opt_haircut_bps: u32,
    mu_ppm: u32,
    _pad: u32,
    spot_e6: i64,
    fwd_e6: [i64; MAX_EXPIRIES],
    scenarios: [ScenarioDef; MAX_SCENARIOS],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PortfolioHeader {
    magic: u32,
    n_blocks: u32,
    cash_e6: i64,
    spot_delta_e6: i64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct PosBlock {
    q_call_e6: [i64; 8],
    q_put_e6: [i64; 8],
    expiry_id: u32,
    block_id: u32,
    _pad: [u64; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MarginResult {
    equity_e6: i64,
    mtm_e6: i64,
    regular_loss_e6: i64,
    tail_loss_e6: i64,
    im_e6: i64,
    mm_e6: i64,
    h_opt_e6: i64,
    flags: u8,
    _pad: [u8; 7],
}

fn bytes_of<T>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>()) }
}

fn slice_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * size_of::<T>()) }
}

fn align_pad(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587
                                        + t * (-0.82215223 + t * 0.17087277)))))))))
        .exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

fn ncdf_f64(x: f64) -> f64 {
    0.5 * erfc_approx(-x * std::f64::consts::FRAC_1_SQRT_2)
}

fn b76_call_f64(fwd: f64, strike: f64, total_vol: f64) -> f64 {
    if total_vol <= 1e-12 {
        return (fwd - strike).max(0.0);
    }
    let d1 = (fwd / strike).ln() / total_vol + 0.5 * total_vol;
    let d2 = d1 - total_vol;
    (fwd * ncdf_f64(d1) - strike * ncdf_f64(d2)).max(0.0)
}

fn ln_u64_q30_ref(n: u64) -> i64 {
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
    let k_ln2 = (((k as i128) * (LN2_Q62 as i128) + (1i128 << 31)) >> 32) as i64;
    k_ln2 + series
}

fn mul_d1_ref(x: i64, inv: i64) -> i64 {
    let hi = ((x >> 20).wrapping_mul(inv)) >> 10;
    let lo = (((x as u64 & 0xF_FFFF).wrapping_mul(inv as u64)) >> 30) as i64;
    hi.wrapping_add(lo)
}

fn cdf_ref(d: i64) -> i64 {
    let neg = d < 0;
    let abs_d = d.unsigned_abs();
    let x = abs_d.min((8u64 << 30) - 1);
    let j = (x >> 29) as usize;
    let u = ((x & ((1u64 << 29) - 1)) as i64) - (1i64 << 28);
    let mut p = CDF_T[DEG][j];
    for i in (0..DEG).rev() {
        p = CDF_T[i][j].wrapping_add(p.wrapping_mul(u) >> 30);
    }
    let n = (p + (1i64 << (CDF_E - 1))) >> CDF_E;
    if neg { ONE_Q30 - n } else { n }
}

struct BuiltCase {
    listing: ListingHeader,
    blocks: Vec<StrikeBlock>,
    mkt: MarketGrid,
    pf_hdr: PortfolioHeader,
    pos_blocks: Vec<PosBlock>,
    // Raw SVI vols for f64 Black-76 accuracy comparison
    block_svi_vols: Vec<[[f64; 8]; VOL_STATES]>,
    listing_bytes: Vec<u8>,
    market_bytes: Vec<u8>,
    pf_bytes: Vec<u8>,
    active_contracts: usize,
}

fn build_scenario_grid(n_scenarios: usize) -> [ScenarioDef; MAX_SCENARIOS] {
    let mut out = [ScenarioDef {
        r_q30: ONE_Q30,
        ln_r_q30: 0,
        tail_weight_ppm: 1_000_000,
        vol_state: 0,
        is_tail: 0,
        _pad: [0; 2],
    }; MAX_SCENARIOS];

    // Slot 0 = live MTM base cell (r = 1.0, vol_state = 0).
    let mut idx = 1usize;
    let tail_count = if n_scenarios >= 19 { 6 } else { 2 };
    let reg_count = n_scenarios - tail_count;

    // Regular scenarios spanning [-20%, +20%] across 3 vol states (base / up / down).
    for k in 0..reg_count {
        let frac = if reg_count <= 1 {
            0.0
        } else {
            -1.0 + 2.0 * (k as f64) / ((reg_count - 1) as f64)
        };
        let r = (1.0 + 0.20 * frac).max(0.5);
        let vs = match k % 3 {
            0 => 1u8, // vol_up
            1 => 2u8, // vol_down
            _ => 0u8, // base
        };
        out[idx] = ScenarioDef {
            r_q30: (r * (ONE_Q30 as f64)).round() as i64,
            ln_r_q30: (r.ln() * (ONE_Q30 as f64)).round() as i64,
            tail_weight_ppm: 1_000_000,
            vol_state: vs,
            is_tail: 0,
            _pad: [0; 2],
        };
        idx += 1;
    }

    // Damped tail scenarios ([-45%, -35%, -28%, +30%, +40%, +55%], w_t = 0.45..0.60).
    let tail_mults: [(f64, u32); 6] = [
        (0.55, 450_000),
        (0.65, 500_000),
        (0.72, 600_000),
        (1.30, 600_000),
        (1.40, 500_000),
        (1.55, 450_000),
    ];
    for t in 0..tail_count {
        let (r, w_ppm) = tail_mults[t % tail_mults.len()];
        out[idx] = ScenarioDef {
            r_q30: (r * (ONE_Q30 as f64)).round() as i64,
            ln_r_q30: (r.ln() * (ONE_Q30 as f64)).round() as i64,
            tail_weight_ppm: w_ppm,
            vol_state: 1, // tail stress pairs with vol_up
            is_tail: 1,
            _pad: [0; 2],
        };
        idx += 1;
    }
    assert_eq!(idx, n_scenarios + 1);
    out
}

fn build_options_case(n_blocks: usize, n_scenarios: usize, wide_edge: bool) -> BuiltCase {
    // 4 realistic expiries: 1d, 7d, 30d, 90d, with SVI params (a, b, rho, m, sigma) anchored at $100k.
    let n_expiries = if n_blocks >= 4 { 4 } else { n_blocks.min(4) };
    let exp_specs: [(f64, f64, f64, f64, f64, f64); 4] = [
        // (T_years, a, b, rho, m, sigma)
        (1.0 / 365.0, 0.0004, 0.0045, -0.35, 0.00, 0.06),
        (7.0 / 365.0, 0.0032, 0.0180, -0.30, 0.01, 0.10),
        (30.0 / 365.0, 0.0150, 0.0550, -0.25, 0.02, 0.15),
        (90.0 / 365.0, 0.0480, 0.1200, -0.20, 0.03, 0.22),
    ];
    let anchor_spot = 100_000.0f64;
    let vol_mults = [1.0f64, 1.45, 0.72]; // base, vol_up, vol_down

    let mut listing = ListingHeader {
        magic: MAGIC_LISTING,
        n_expiries: n_expiries as u32,
        n_blocks: n_blocks as u32,
        _pad: 0,
        expiry_block_start: [0; MAX_EXPIRIES],
        expiry_block_count: [0; MAX_EXPIRIES],
    };

    let mut blocks = Vec::with_capacity(n_blocks);
    let mut block_svi_vols = Vec::with_capacity(n_blocks);
    let mut pos_blocks = Vec::with_capacity(n_blocks);
    let mut active_contracts = 0usize;

    let base_per_exp = n_blocks / n_expiries;
    let rem = n_blocks % n_expiries;
    let mut blk_cursor = 0u32;

    for e in 0..n_expiries {
        let cnt = base_per_exp + usize::from(e < rem);
        listing.expiry_block_start[e] = blk_cursor;
        listing.expiry_block_count[e] = cnt as u32;
        blk_cursor += cnt as u32;

        let (t_yr, a, b, rho, m, sigma) = exp_specs[e];
        let f0 = anchor_spot * (1.0 + 0.04 * t_yr);
        let n_strikes_exp = cnt * 8;

        for local_b in 0..cnt {
            let mut sb = StrikeBlock {
                strike_e6: [0; 8],
                base_q30: [[0; 8]; VOL_STATES],
                inv_s_q30: [[0; 8]; VOL_STATES],
                s_q30: [[0; 8]; VOL_STATES],
            };
            let mut vols_f64 = [[0.0f64; 8]; VOL_STATES];
            let mut qc = [0i64; 8];
            let mut qp = [0i64; 8];

            for lane in 0..8 {
                let s_idx = local_b * 8 + lane;
                let frac = if n_strikes_exp <= 1 {
                    0.0
                } else {
                    -0.35 + 0.70 * (s_idx as f64) / ((n_strikes_exp - 1) as f64)
                };
                let strike_usd = (anchor_spot * (1.0 + frac) / 250.0).round() * 250.0;
                let k_e6 = (strike_usd * 1e6).round() as i64;
                sb.strike_e6[lane] = k_e6;

                let log_m = (strike_usd / f0).ln();
                let d = log_m - m;
                let total_var = (a + b * (rho * d + (d * d + sigma * sigma).sqrt())).max(1e-5);
                let s0 = total_var.sqrt();
                let ln_k = ln_u64_q30_ref(k_e6 as u64);

                for v in 0..VOL_STATES {
                    let sv = (s0 * vol_mults[v]).max(0.015);
                    vols_f64[v][lane] = sv;
                    let s_q30 = (sv * (ONE_Q30 as f64)).round() as i64;
                    let inv_s_q30 = (((1u128 << 60) + (s_q30 as u128 / 2)) / (s_q30 as u128)) as i64;
                    let half_s2_q30 = ((0.5 * sv * sv) * (ONE_Q30 as f64)).round() as i64;
                    sb.s_q30[v][lane] = s_q30;
                    sb.inv_s_q30[v][lane] = inv_s_q30;
                    sb.base_q30[v][lane] = half_s2_q30 - ln_k;
                }

                // Realistic multi-leg options book (strangles, butterflies, ratio spreads, wings).
                let tag = (e * 31 + local_b * 13 + lane * 7) % 11;
                if wide_edge && e == 0 && local_b == 0 && lane == 0 {
                    // $50B notional on one strike -> triggers wide > 2^52 exact i128 fallback
                    qc[lane] = -500_000_000_000i64; // -500,000 BTC
                    qp[lane] = 200_000_000_000i64;
                } else {
                    qc[lane] = match tag {
                        0 | 3 => -2_500_000, // short 2.5 calls
                        1 | 4 => 1_750_000,  // long 1.75 calls
                        2 => -4_000_000,
                        5 | 6 => 3_000_000,
                        7 => 0,
                        _ => -1_250_000,
                    };
                    qp[lane] = match (tag + 3) % 11 {
                        0 | 2 => -3_000_000, // short 3.0 puts
                        1 | 5 => 2_000_000,
                        3 | 4 => 0,
                        6 => -1_500_000,
                        _ => 1_000_000,
                    };
                }
                if qc[lane] != 0 {
                    active_contracts += 1;
                }
                if qp[lane] != 0 {
                    active_contracts += 1;
                }
            }

            blocks.push(sb);
            block_svi_vols.push(vols_f64);
            pos_blocks.push(PosBlock {
                q_call_e6: qc,
                q_put_e6: qp,
                expiry_id: e as u32,
                block_id: local_b as u32,
                _pad: [0; 7],
            });
        }
    }

    // Live spot shifted +4.3% away from listing anchor ($104,300) to prove listing is index-independent.
    let live_spot = 104_300.0f64;
    let mut fwd_e6 = [0i64; MAX_EXPIRIES];
    for e in 0..n_expiries {
        let t_yr = exp_specs[e].0;
        fwd_e6[e] = (live_spot * (1.0 + 0.045 * t_yr) * 1e6).round() as i64;
    }

    let mkt = MarketGrid {
        magic: MAGIC_MARKET,
        n_expiries: n_expiries as u32,
        n_scenarios: n_scenarios as u32,
        naked_floor_bps: 400, // 4%
        gross_floor_bps: 25,  // 0.25%
        opt_haircut_bps: 1500, // 15% H_opt
        mu_ppm: 600_000,      // MM = 0.60 * req + H_opt
        _pad: 0,
        spot_e6: (live_spot * 1e6).round() as i64,
        fwd_e6,
        scenarios: build_scenario_grid(n_scenarios),
    };

    let pf_hdr = PortfolioHeader {
        magic: MAGIC_PORTFOLIO,
        n_blocks: pos_blocks.len() as u32,
        cash_e6: 50_000_000_000_000,      // $50M cash
        spot_delta_e6: 4_500_000_000_000, // $4.5M delta hedge
    };

    let mut listing_bytes = Vec::new();
    listing_bytes.extend_from_slice(bytes_of(&listing));
    align_pad(&mut listing_bytes, 64);
    listing_bytes.extend_from_slice(slice_bytes(&blocks));

    let market_bytes = bytes_of(&mkt).to_vec();

    let mut pf_bytes = Vec::new();
    pf_bytes.extend_from_slice(bytes_of(&pf_hdr));
    align_pad(&mut pf_bytes, 64);
    pf_bytes.extend_from_slice(slice_bytes(&pos_blocks));

    BuiltCase {
        listing,
        blocks,
        mkt,
        pf_hdr,
        pos_blocks,
        block_svi_vols,
        listing_bytes,
        market_bytes,
        pf_bytes,
        active_contracts,
    }
}

fn evaluate_margin_ref_fixed(c: &BuiltCase) -> MarginResult {
    let n_exp = c.listing.n_expiries as usize;
    let total_cells = (c.mkt.n_scenarios as usize) + 1;

    let mut opt_val_cell = vec![0i128; total_cells];
    let mut pos_exp_mtm_sum: u128 = 0;
    let mut short_qty: u128 = 0;
    let mut gross_qty: u128 = 0;
    let mut put_f_tot: i128 = 0;
    let mut put_k_tot: i128 = 0;
    let mut a_cell_tot = vec![0i128; total_cells];
    let mut b_cell_tot = vec![0i128; total_cells];

    for e in 0..n_exp {
        let fwd_e6 = c.mkt.fwd_e6[e];
        let ln_f = ln_u64_q30_ref(fwd_e6 as u64);
        let exp_pbs: Vec<&PosBlock> = c
            .pos_blocks
            .iter()
            .filter(|pb| pb.expiry_id as usize == e)
            .collect();
        if exp_pbs.is_empty() {
            continue;
        }

        let mut put_f: i128 = 0;
        let mut put_k: i128 = 0;
        for pb in &exp_pbs {
            let blk_idx = (c.listing.expiry_block_start[e] + pb.block_id) as usize;
            let sb = &c.blocks[blk_idx];
            let mut exp_put_q: i128 = 0;
            let mut exp_put_k_raw: i128 = 0;
            for lane in 0..8 {
                let qc = pb.q_call_e6[lane];
                let qp = pb.q_put_e6[lane];
                gross_qty += qc.unsigned_abs() as u128 + qp.unsigned_abs() as u128;
                if qc < 0 {
                    short_qty += qc.unsigned_abs() as u128;
                }
                if qp < 0 {
                    short_qty += qp.unsigned_abs() as u128;
                }
                if qp != 0 {
                    exp_put_q += qp as i128;
                    exp_put_k_raw += (qp as i128) * (sb.strike_e6[lane] as i128);
                }
            }
            if exp_put_q != 0 {
                put_f += (exp_put_q * (fwd_e6 as i128)).div_euclid(1_000_000);
                put_k += exp_put_k_raw.div_euclid(1_000_000);
            }
        }
        put_f_tot += put_f;
        put_k_tot += put_k;

        for cell in 0..total_cells {
            let sd = &c.mkt.scenarios[cell];
            let ln_f_c = ln_f.wrapping_add(sd.ln_r_q30);
            let vs = sd.vol_state as usize;
            let mut a_hi_sum: i128 = 0;
            let mut a_lo_sum: i128 = 0;
            let mut b_hi_sum: i128 = 0;
            let mut b_lo_sum: i128 = 0;
            let mut a_wide: i128 = 0;
            let mut b_wide: i128 = 0;

            for pb in &exp_pbs {
                let blk_idx = (c.listing.expiry_block_start[e] + pb.block_id) as usize;
                let sb = &c.blocks[blk_idx];
                let mut wide = false;
                let mut qf_arr = [0i128; 8];
                let mut qk_arr = [0i128; 8];
                for lane in 0..8 {
                    let qm = (pb.q_call_e6[lane] as i128) + (pb.q_put_e6[lane] as i128);
                    let qf = (qm * (fwd_e6 as i128)).div_euclid(1_000_000);
                    let qk = (qm * (sb.strike_e6[lane] as i128)).div_euclid(1_000_000);
                    qf_arr[lane] = qf;
                    qk_arr[lane] = qk;
                    if qf.unsigned_abs() >= FAST_LIM || qk.unsigned_abs() >= FAST_LIM {
                        wide = true;
                    }
                }
                if !wide {
                    let mut la_hi: i64 = 0;
                    let mut la_lo: i64 = 0;
                    let mut lb_hi: i64 = 0;
                    let mut lb_lo: i64 = 0;
                    for lane in 0..8 {
                        let d1 = mul_d1_ref(
                            ln_f_c.wrapping_add(sb.base_q30[vs][lane]),
                            sb.inv_s_q30[vs][lane],
                        );
                        let d2 = d1.wrapping_sub(sb.s_q30[vs][lane]);
                        let n1 = cdf_ref(d1);
                        let n2 = cdf_ref(d2);
                        let qf64 = qf_arr[lane] as i64;
                        let qk64 = qk_arr[lane] as i64;
                        la_hi = la_hi.wrapping_add((qf64 >> 32).wrapping_mul(n1));
                        la_lo = la_lo.wrapping_add(
                            (((qf64 as u64 & 0xFFFF_FFFF).wrapping_mul(n1 as u64)) >> 30) as i64,
                        );
                        lb_hi = lb_hi.wrapping_add((qk64 >> 32).wrapping_mul(n2));
                        lb_lo = lb_lo.wrapping_add(
                            (((qk64 as u64 & 0xFFFF_FFFF).wrapping_mul(n2 as u64)) >> 30) as i64,
                        );
                    }
                    a_hi_sum += la_hi as i128;
                    a_lo_sum += la_lo as i128;
                    b_hi_sum += lb_hi as i128;
                    b_lo_sum += lb_lo as i128;
                } else {
                    for lane in 0..8 {
                        let qm = (pb.q_call_e6[lane] as i128) + (pb.q_put_e6[lane] as i128);
                        if qm == 0 {
                            continue;
                        }
                        let d1 = mul_d1_ref(
                            ln_f_c.wrapping_add(sb.base_q30[vs][lane]),
                            sb.inv_s_q30[vs][lane],
                        );
                        let d2 = d1.wrapping_sub(sb.s_q30[vs][lane]);
                        let n1 = cdf_ref(d1);
                        let n2 = cdf_ref(d2);
                        a_wide += (qf_arr[lane] * (n1 as i128)) >> 30;
                        b_wide += (qk_arr[lane] * (n2 as i128)) >> 30;
                    }
                }
            }
            let a_sum = (a_hi_sum << 2) + a_lo_sum + a_wide;
            let b_sum = (b_hi_sum << 2) + b_lo_sum + b_wide;
            if cell == 0 {
                let scaled_a = ((a_sum - put_f) * (sd.r_q30 as i128)) >> 30;
                let v_exp = scaled_a - b_sum + put_k;
                opt_val_cell[0] += v_exp;
                if v_exp > 0 {
                    pos_exp_mtm_sum += v_exp as u128;
                }
            } else {
                a_cell_tot[cell] += a_sum;
                b_cell_tot[cell] += b_sum;
            }
        }
    }

    for cell in 1..total_cells {
        let sd = &c.mkt.scenarios[cell];
        let scaled_a = ((a_cell_tot[cell] - put_f_tot) * (sd.r_q30 as i128)) >> 30;
        opt_val_cell[cell] = scaled_a - b_cell_tot[cell] + put_k_tot;
    }

    let mtm_e6 = opt_val_cell[0] as i64;
    let equity_e6 = c.pf_hdr.cash_e6 + mtm_e6;
    let h_opt_e6 = (pos_exp_mtm_sum * (c.mkt.opt_haircut_bps as u128)).div_ceil(10_000) as i64;

    let mut regular_loss_e6: i64 = 0;
    let mut tail_loss_e6: i64 = 0;
    for cell in 1..total_cells {
        let sd = &c.mkt.scenarios[cell];
        let opt_pnl = opt_val_cell[cell] - opt_val_cell[0];
        let lin_pnl = ((c.pf_hdr.spot_delta_e6 as i128) * ((sd.r_q30 - ONE_Q30) as i128)) >> 30;
        if sd.is_tail == 0 {
            let loss = -(opt_pnl + lin_pnl) as i64;
            regular_loss_e6 = regular_loss_e6.max(loss);
        } else {
            let raw_loss = -(opt_pnl + lin_pnl.min(0));
            if raw_loss > 0 {
                let tl = ((raw_loss as u128) * (sd.tail_weight_ppm as u128)).div_ceil(1_000_000)
                    as i64;
                tail_loss_e6 = tail_loss_e6.max(tl);
            }
        }
    }

    let spot_u = c.mkt.spot_e6 as u128;
    let naked_floor = (short_qty * spot_u * (c.mkt.naked_floor_bps as u128))
        .div_ceil(10_000_000_000) as i64;
    let gross_floor = (gross_qty * spot_u * (c.mkt.gross_floor_bps as u128))
        .div_ceil(10_000_000_000) as i64;
    let req = regular_loss_e6
        .max(tail_loss_e6)
        .max(naked_floor)
        .max(gross_floor);
    let im_e6 = req + h_opt_e6;
    let mm_e6 = ((req as u128) * (c.mkt.mu_ppm as u128)).div_ceil(1_000_000) as i64 + h_opt_e6;
    let flags = ((equity_e6 >= im_e6) as u8) | (((equity_e6 >= mm_e6) as u8) << 1);
    MarginResult {
        equity_e6,
        mtm_e6,
        regular_loss_e6,
        tail_loss_e6,
        im_e6,
        mm_e6,
        h_opt_e6,
        flags,
        _pad: [0; 7],
    }
}

// Independent native f64 Black-76 evaluator (direct call + put pricing without put-call shortcut)
// to verify fixed-point pricing accuracy against true Black-76.
fn evaluate_margin_ref_f64(c: &BuiltCase) -> (f64, f64) {
    let total_cells = (c.mkt.n_scenarios as usize) + 1;
    let mut opt_val = vec![0.0f64; total_cells];
    let mut pos_exp_mtm = 0.0f64;
    let mut short_qty = 0.0f64;
    let mut gross_qty = 0.0f64;

    for e in 0..(c.listing.n_expiries as usize) {
        let fwd0 = (c.mkt.fwd_e6[e] as f64) * 1e-6;
        let mut exp_mtm = 0.0f64;
        for pb in c.pos_blocks.iter().filter(|p| p.expiry_id as usize == e) {
            let blk_idx = (c.listing.expiry_block_start[e] + pb.block_id) as usize;
            let sb = &c.blocks[blk_idx];
            let vols = &c.block_svi_vols[blk_idx];
            for lane in 0..8 {
                let qc = (pb.q_call_e6[lane] as f64) * 1e-6;
                let qp = (pb.q_put_e6[lane] as f64) * 1e-6;
                gross_qty += qc.abs() + qp.abs();
                if qc < 0.0 {
                    short_qty += -qc;
                }
                if qp < 0.0 {
                    short_qty += -qp;
                }
                if qc == 0.0 && qp == 0.0 {
                    continue;
                }
                let k = (sb.strike_e6[lane] as f64) * 1e-6;
                for cell in 0..total_cells {
                    let sd = &c.mkt.scenarios[cell];
                    let r = (sd.r_q30 as f64) / (ONE_Q30 as f64);
                    let f = fwd0 * r;
                    let w = vols[sd.vol_state as usize][lane];
                    let call = b76_call_f64(f, k, w);
                    let put = (call - (f - k)).max(0.0);
                    let v = qc * call + qp * put;
                    opt_val[cell] += v;
                    if cell == 0 {
                        exp_mtm += v;
                    }
                }
            }
        }
        if exp_mtm > 0.0 {
            pos_exp_mtm += exp_mtm;
        }
    }

    let h_opt = pos_exp_mtm * (c.mkt.opt_haircut_bps as f64) / 10_000.0;
    let spot = (c.mkt.spot_e6 as f64) * 1e-6;
    let delta = (c.pf_hdr.spot_delta_e6 as f64) * 1e-6;
    let mut reg_loss = 0.0f64;
    let mut tail_loss = 0.0f64;
    for cell in 1..total_cells {
        let sd = &c.mkt.scenarios[cell];
        let r = (sd.r_q30 as f64) / (ONE_Q30 as f64);
        let opt_pnl = opt_val[cell] - opt_val[0];
        let lin_pnl = delta * (r - 1.0);
        if sd.is_tail == 0 {
            reg_loss = reg_loss.max(-(opt_pnl + lin_pnl));
        } else {
            let raw = -(opt_pnl + lin_pnl.min(0.0));
            if raw > 0.0 {
                tail_loss = tail_loss.max(raw * (sd.tail_weight_ppm as f64) * 1e-6);
            }
        }
    }
    let naked = short_qty * spot * (c.mkt.naked_floor_bps as f64) / 10_000.0;
    let gross = gross_qty * spot * (c.mkt.gross_floor_bps as f64) / 10_000.0;
    let im = reg_loss.max(tail_loss).max(naked).max(gross) + h_opt;
    (opt_val[0], im)
}

fn decode_result(bytes: &[u8]) -> MarginResult {
    assert_eq!(bytes.len(), size_of::<MarginResult>());
    unsafe { *(bytes.as_ptr() as *const MarginResult) }
}

fn make_ixn(
    program_id: Pubkey,
    listing_key: Pubkey,
    mkt_key: Pubkey,
    pf_key: Pubkey,
    mode: u8,
    n_vals: u8,
) -> Instruction {
    Instruction::new_with_bytes(
        program_id,
        &[mode, n_vals],
        vec![
            AccountMeta::new_readonly(listing_key, false),
            AccountMeta::new_readonly(mkt_key, false),
            AccountMeta::new_readonly(pf_key, false),
        ],
    )
}

fn run_once(
    seashell: &mut Seashell,
    program_id: Pubkey,
    listing_key: Pubkey,
    mkt_key: Pubkey,
    pf_key: Pubkey,
    mode: u8,
    n_vals: u8,
    interpret: bool,
) -> (u64, MarginResult) {
    let ixn = make_ixn(program_id, listing_key, mkt_key, pf_key, mode, n_vals);
    let res = if interpret {
        seashell.clear_profiler();
        seashell.profile_instruction(ixn)
    } else {
        seashell.process_instruction(ixn)
    };
    assert!(res.error.is_none(), "mode={mode} interp={interpret} failed: {:?}", res.error);
    (res.compute_units_consumed, decode_result(&res.return_data))
}

fn median_jit_us(
    seashell: &mut Seashell,
    program_id: Pubkey,
    listing_key: Pubkey,
    mkt_key: Pubkey,
    pf_key: Pubkey,
    mode: u8,
    n_vals: u8,
    runs: usize,
) -> f64 {
    let ixn = make_ixn(program_id, listing_key, mkt_key, pf_key, mode, n_vals);
    for _ in 0..3 {
        let r = seashell.process_instruction(ixn.clone());
        assert!(r.error.is_none());
    }
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        let r = seashell.process_instruction(ixn.clone());
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        assert!(r.error.is_none());
        times.push(dt);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[runs / 2]
}

fn main() {
    let so_path = std::env::var("SIMD_MARGIN_SO").unwrap_or_else(|_| {
        format!(
            "{}/program/target/deploy/simd_margin_program.so",
            env!("CARGO_MANIFEST_DIR")
        )
    });
    let bytes = std::fs::read(&so_path).unwrap_or_else(|e| {
        panic!("failed to read {so_path}: {e}\nbuild first: (cd program && cargo +nightly build-sbpf --offline)")
    });

    let mut seashell = Seashell::new();
    seashell.compute_budget.compute_unit_limit = 1 << 32;
    let program_id = Pubkey::new_unique();
    seashell.load_program_from_bytes(program_id, &bytes);
    let entry = seashell
        .accounts_db
        .programs
        .find(&program_id)
        .expect("program cached");

    // 1. Wide >2^52 ($50B single-strike) fallback verification
    {
        let edge = build_options_case(2, 19, true);
        let expected = evaluate_margin_ref_fixed(&edge);
        let l_key = Pubkey::new_unique();
        let m_key = Pubkey::new_unique();
        let p_key = Pubkey::new_unique();
        for (k, d) in [(l_key, edge.listing_bytes), (m_key, edge.market_bytes), (p_key, edge.pf_bytes)] {
            seashell.set_account(
                k,
                Account { lamports: 1_000_000_000, data: d, owner: program_id, executable: false, rent_epoch: 0 },
            );
        }
        let (sc_cu, sc_res) = run_once(&mut seashell, program_id, l_key, m_key, p_key, 0, 1, false);
        let (sc_icu, sc_ires) = run_once(&mut seashell, program_id, l_key, m_key, p_key, 0, 1, true);
        let (sv_cu, sv_res) = run_once(&mut seashell, program_id, l_key, m_key, p_key, 1, 1, false);
        let (sv_icu, sv_ires) = run_once(&mut seashell, program_id, l_key, m_key, p_key, 1, 1, true);
        assert_eq!(sc_res, expected, "wide edge scalar jit != ref");
        assert_eq!(sc_ires, expected, "wide edge scalar interp != ref");
        assert_eq!(sv_res, expected, "wide edge simd jit != ref");
        assert_eq!(sv_ires, expected, "wide edge simd interp != ref");
        assert_eq!(sc_cu, sc_icu);
        assert_eq!(sv_cu, sv_icu);
        println!(
            "wide >2^52 ($50B strike) fallback parity OK: scalar {sc_cu} CU vs simd {sv_cu} CU ({:.2}x)",
            sc_cu as f64 / sv_cu as f64
        );
    }

    // 2. Representative non-precomputed on-chain Black-76 + sticky-strike SVI portfolio margin cases
    //    (n_blocks * 8 strikes; call+put merged per strike via exact put-call parity)
    let cases: &[(usize, usize, u8, &str)] = &[
        (2, 19, 1, "16s x 19 1v"),
        (2, 19, 5, "16s x 19 5v"),
        (4, 19, 1, "32s x 19 1v"),
        (4, 19, 5, "32s x 19 5v"),
        (8, 19, 1, "64s x 19 1v"),
        (8, 19, 5, "64s x 19 5v"),
        (8, 37, 1, "64s x 37 1v"),
        (8, 37, 5, "64s x 37 5v"),
        (8, 64, 1, "64s x 64 1v"),
        (25, 19, 1, "200s x 19 1v"),
        (25, 19, 5, "200s x 19 5v"),
        (25, 37, 1, "200s x 37 1v"),
        (25, 64, 1, "200s x 64 1v"),
        (50, 19, 1, "400s x 19 1v"),
    ];

    let mut max_im_rel_err = 0.0f64;
    let mut max_mtm_abs_err = 0.0f64;

    println!();
    println!(
        "{:<14} | {:>4} | {:>10} | {:>10} | {:>6} | {:>9} | {:>9} | {:>6} | {:>10} | {:>11}",
        "case", "legs", "scalar CU", "simd CU", "CU x", "scalar us", "simd us", "wall x", "1.4M fit", "CU/stk-cell"
    );
    println!("{}", "-".repeat(120));

    let runs = 15;
    for &(n_blocks, n_scenarios, n_vals, label) in cases {
        let built = build_options_case(n_blocks, n_scenarios, false);
        let expected = evaluate_margin_ref_fixed(&built);
        let (f64_mtm, f64_im) = evaluate_margin_ref_f64(&built);
        let fixed_mtm = (expected.mtm_e6 as f64) * 1e-6;
        let fixed_im = (expected.im_e6 as f64) * 1e-6;
        max_mtm_abs_err = max_mtm_abs_err.max((fixed_mtm - f64_mtm).abs());
        if f64_im > 1.0 {
            max_im_rel_err = max_im_rel_err.max((fixed_im - f64_im).abs() / f64_im);
        }

        let l_key = Pubkey::new_unique();
        let m_key = Pubkey::new_unique();
        let p_key = Pubkey::new_unique();
        for (k, d) in [
            (l_key, built.listing_bytes),
            (m_key, built.market_bytes),
            (p_key, built.pf_bytes),
        ] {
            seashell.set_account(
                k,
                Account { lamports: 1_000_000_000, data: d, owner: program_id, executable: false, rent_epoch: 0 },
            );
        }

        let jit_before = entry.stats.jit_invocations.load(Ordering::Relaxed);
        let int_before = entry.stats.interpreted_invocations.load(Ordering::Relaxed);

        let (sc_cu, sc_res) = run_once(&mut seashell, program_id, l_key, m_key, p_key, 0, n_vals, false);
        let (sc_icu, sc_ires) = run_once(&mut seashell, program_id, l_key, m_key, p_key, 0, n_vals, true);
        let (sv_cu, sv_res) = run_once(&mut seashell, program_id, l_key, m_key, p_key, 1, n_vals, false);
        let (sv_icu, sv_ires) = run_once(&mut seashell, program_id, l_key, m_key, p_key, 1, n_vals, true);

        assert_eq!(entry.stats.jit_invocations.load(Ordering::Relaxed) - jit_before, 2);
        assert_eq!(entry.stats.interpreted_invocations.load(Ordering::Relaxed) - int_before, 2);
        assert_eq!(sc_res, expected, "{label}: scalar jit != ref");
        assert_eq!(sc_ires, expected, "{label}: scalar interp != ref");
        assert_eq!(sv_res, expected, "{label}: simd jit != ref");
        assert_eq!(sv_ires, expected, "{label}: simd interp != ref");
        assert_eq!(sc_cu, sc_icu, "{label}: scalar jit CU != interp CU");
        assert_eq!(sv_cu, sv_icu, "{label}: simd jit CU != interp CU");

        let sc_us = median_jit_us(&mut seashell, program_id, l_key, m_key, p_key, 0, n_vals, runs);
        let sv_us = median_jit_us(&mut seashell, program_id, l_key, m_key, p_key, 1, n_vals, runs);

        let fit = match (sc_cu <= TX_CU_LIMIT, sv_cu <= TX_CU_LIMIT) {
            (true, true) => "both OK",
            (false, true) => "SIMD ONLY",
            (false, false) => "both OOG",
            (true, false) => "scalar",
        };
        let strike_cells = (n_blocks * 8 * (n_scenarios + 1) * (n_vals as usize)) as f64;
        println!(
            "{:<14} | {:>4} | {:>10} | {:>10} | {:>5.2}x | {:>9.1} | {:>9.1} | {:>5.2}x | {:>10} | {:>5.1}/{:<5.1}",
            label,
            built.active_contracts,
            sc_cu,
            sv_cu,
            sc_cu as f64 / sv_cu as f64,
            sc_us,
            sv_us,
            sc_us / sv_us,
            fit,
            sc_cu as f64 / strike_cells,
            sv_cu as f64 / strike_cells,
        );
    }

    println!(
        "\nfixed-point vs exact f64 Black-76 (spot shifted +4.3% from listing anchor): max |dMTM| = ${max_mtm_abs_err:.4}, max |dIM|/IM = {:.6}%",
        max_im_rel_err * 100.0
    );
}
