threadlocal var bionic_tls_anchor: u8 align(64) = 0;

const std = @import("std");
const qwen4 = @import("qwen4");
const cfg = qwen4.config;
const reader_mod = qwen4.reader;
const c = struct {
    pub const VK_PIPE_HC_WB_NORM: u32 = 0;
    pub const VK_PIPE_Q8_GEMV: u32 = 1;
    pub const VK_PIPE_BF16_GEMV: u32 = 2;
    pub const VK_PIPE_HC_UP_MIX: u32 = 3;
    pub const VK_PIPE_GDN_FRONT: u32 = 4;
    pub const VK_PIPE_GDN_RECUR: u32 = 5;
    pub const VK_PIPE_WRITEBACK: u32 = 6;
    pub const VK_PIPE_ROUTER_ROUTE: u32 = 7;
    pub const VK_PIPE_MOE_NVFP4: u32 = 8;
    pub const VK_PIPE_SWIGLU: u32 = 9;
    pub const VK_PIPE_SHARED_GUA: u32 = 10;
    pub const VK_PIPE_MOE_COMBINE: u32 = 11;

    pub const TfVkSpv = extern struct {
        words: [*]const u32,
        byte_len: usize,
        binding_count: u32,
        pc_bytes: u32,
        array_mask: u32 = 0,
        array_count: u32 = 0,
    };

    pub extern "c" fn tf_vk_l0_open(pipes: [*]const TfVkSpv, pipe_count: u32) ?*anyopaque;
    pub extern "c" fn tf_vk_l0_close(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_alloc(ctx: *anyopaque, bytes: usize, out_mapped: *?*anyopaque) i32;
    pub extern "c" fn tf_vk_l0_make_set(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, count: u32) i32;
    pub extern "c" fn tf_vk_l0_begin(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_dispatch_nb(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_barrier(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_submit_wait(ctx: *anyopaque) c_int;
};

const spv_hc_wb_norm align(4) = @embedFile("shaders/spv/hc_wb_norm.spv").*;
const spv_q8_gemv align(4) = @embedFile("shaders/spv/q8_gemv.spv").*;
const spv_bf16_gemv align(4) = @embedFile("shaders/spv/bf16_gemv.spv").*;
const spv_hc_up_mix align(4) = @embedFile("shaders/spv/hc_up_mix.spv").*;
const spv_gdn_front align(4) = @embedFile("shaders/spv/gdn_front.spv").*;
const spv_gdn_recur align(4) = @embedFile("shaders/spv/gdn_recur.spv").*;
const spv_writeback align(4) = @embedFile("shaders/spv/writeback.spv").*;
const spv_router_route align(4) = @embedFile("shaders/spv/router_route.spv").*;
const spv_moe_nvfp4 align(4) = @embedFile("shaders/spv/moe_nvfp4_tg32.spv").*;
const spv_swiglu align(4) = @embedFile("shaders/spv/swiglu.spv").*;
const spv_shared_gua align(4) = @embedFile("shaders/spv/shared_gate_up_act.spv").*;
const spv_moe_combine align(4) = @embedFile("shaders/spv/moe_combine_shared.spv").*;

fn spvMoe(bytes: []const u8, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    var s = spv(bytes, bindings, pc_bytes);
    s.array_mask = (1 << 1) | (1 << 2);
    s.array_count = 32;
    return s;
}

fn spv(bytes: []const u8, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{
        .words = @ptrCast(@alignCast(bytes.ptr)),
        .byte_len = bytes.len,
        .binding_count = bindings,
        .pc_bytes = pc_bytes,
    };
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

inline fn bf(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn roundBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fffffff) > 0x7f800000) return @intCast((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

inline fn cut(x: f32) f32 {
    return bf(roundBf16(x));
}

inline fn sigmoid(x: f32) f32 {
    const e = @exp(-@abs(x));
    return (if (x < 0) e else @as(f32, 1)) / (1 + e);
}

inline fn silu(x: f32) f32 {
    const e = @exp(-@abs(x));
    return (if (x < 0) x * e else x) / (1 + e);
}

fn fp8Slow(code: u8) f32 {
    const e: i32 = (code >> 3) & 15;
    const m: u8 = code & 7;
    if (e == 15 and m == 7) return std.math.nan(f32);
    const v = if (e == 0) std.math.ldexp(@as(f32, @floatFromInt(m)), -9) else std.math.ldexp(@as(f32, @floatFromInt(8 + m)), e - 10);
    return if (code & 128 != 0) -v else v;
}

const fp8_table: [256]f32 = blk: {
    @setEvalBranchQuota(20000);
    var t: [256]f32 = undefined;
    for (0..256) |i| t[i] = fp8Slow(@intCast(i));
    break :blk t;
};

fn quantizeQ8(src_bf16: []const u8, codes: []u8, scales: []u16, biases: []u16) void {
    const grp: usize = 64;
    const groups = codes.len / grp;
    for (0..groups) |g| {
        const w = src_bf16[g * grp * 2 ..][0 .. grp * 2];
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        for (0..grp) |i| {
            const v = bf(std.mem.readInt(u16, w[i * 2 ..][0..2], .little));
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const span = hi - lo;
        const scale = if (span > 0) span / 255.0 else 0.0;
        const inv = if (scale > 0) 1.0 / scale else 0.0;
        const sb = roundBf16(scale);
        const bb = roundBf16(lo);
        scales[g] = sb;
        biases[g] = bb;
        const b_f = bf(bb);
        for (0..grp) |i| {
            const v = bf(std.mem.readInt(u16, w[i * 2 ..][0..2], .little));
            const q = @round(std.math.clamp((v - b_f) * inv, 0.0, 255.0));
            codes[g * grp + i] = @intFromFloat(q);
        }
    }
}

const VkBuf = struct {
    id: i32,
    ptr: [*]u8,
    len: usize,

    fn alloc(vk: *anyopaque, bytes: usize) !VkBuf {
        var mapped: ?*anyopaque = null;
        const id = c.tf_vk_l0_alloc(vk, bytes, &mapped);
        if (id < 0 or mapped == null) return error.VkAllocFailed;
        return .{ .id = id, .ptr = @ptrCast(mapped.?), .len = bytes };
    }

    fn asU16(b: VkBuf) []u16 {
        return std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asF32(b: VkBuf) []f32 {
        return std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asU32(b: VkBuf) []u32 {
        return std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
};

const Q8Mat = struct {
    n: u32,
    k: u32,
    w: VkBuf,
    s: VkBuf,
    b: VkBuf,
};

fn loadQ8(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32) !Q8Mat {
    const t = try r.get(name);
    const elems: usize = @as(usize, n) * @as(usize, k);
    const groups = elems / 64;
    if (t.bytes.len != elems * 2) return error.ShapeMismatch;
    const wb = try VkBuf.alloc(vk, elems);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    quantizeQ8(t.bytes, wb.ptr[0..elems], sb.asU16(), bb.asU16());
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadBf16(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, elems: usize) !VkBuf {
    const t = try r.get(name);
    if (t.bytes.len != elems * 2) return error.ShapeMismatch;
    const b = try VkBuf.alloc(vk, elems * 2);
    @memcpy(b.ptr[0 .. elems * 2], t.bytes);
    return b;
}

fn loadF32Vec(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, elems: usize, add_one: bool) !VkBuf {
    const t = try r.get(name);
    const b = try VkBuf.alloc(vk, elems * 4);
    const dst = b.asF32();
    if (t.dtype == .f32) {
        const src = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(t.bytes)));
        for (dst, src) |*d, v| d.* = if (add_one) v + 1.0 else v;
    } else if (t.dtype == .bf16) {
        for (0..elems) |i| {
            const v = bf(std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little));
            dst[i] = if (add_one) v + 1.0 else v;
        }
    } else return error.UnsupportedDtype;
    return b;
}

// ---------- Exact Fold8 CPU Reference for Layer 0 (HF rounding, 32-lane XOR tree) ----------
fn cpuQ8Gemv(x: []const u16, m: Q8Mat, y: []u16) void {
    const n: usize = m.n;
    const k: usize = m.k;
    const g_cnt = k / 64;
    const w = m.w.ptr[0 .. n * k];
    const sc = m.s.asU16();
    const bi = m.b.asU16();
    for (0..n) |col| {
        var total: f32 = 0;
        for (0..g_cnt) |g| {
            const s = bf(sc[col * g_cnt + g]);
            const b = bf(bi[col * g_cnt + g]);
            var part: [32]f32 = undefined;
            for (0..32) |l| {
                const k0 = g * 64 + l;
                const k1 = k0 + 32;
                const w0 = @mulAdd(f32, @floatFromInt(w[col * k + k0]), s, b);
                const w1 = @mulAdd(f32, @floatFromInt(w[col * k + k1]), s, b);
                part[l] = @mulAdd(f32, bf(x[k1]), w1, @mulAdd(f32, bf(x[k0]), w0, 0));
            }
            inline for (.{ 16, 8, 4, 2, 1 }) |off| {
                var next: [32]f32 = undefined;
                for (0..32) |l| next[l] = part[l] + part[l ^ off];
                part = next;
            }
            total += part[0];
        }
        y[col] = roundBf16(total);
    }
}

fn cpuBf16Gemv(x: []const u16, w: []const u16, n: usize, k: usize, y: []u16) void {
    const g_cnt = k / 64;
    for (0..n) |col| {
        var total: f32 = 0;
        for (0..g_cnt) |g| {
            var part: [32]f32 = undefined;
            for (0..32) |l| {
                const k0 = g * 64 + l;
                const k1 = k0 + 32;
                part[l] = @mulAdd(f32, bf(x[k1]), bf(w[col * k + k1]), @mulAdd(f32, bf(x[k0]), bf(w[col * k + k0]), 0));
            }
            inline for (.{ 16, 8, 4, 2, 1 }) |off| {
                var next: [32]f32 = undefined;
                for (0..32) |l| next[l] = part[l] + part[l ^ off];
                part = next;
            }
            total += part[0];
        }
        y[col] = roundBf16(total);
    }
}

fn cpuNvfp4Gemv(x: []const u16, w: []const u8, s: []const u8, gs: f32, n: usize, k: usize, y: []u16) void {
    const lut = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    const kh = k / 2;
    const ks = k / 16;
    const g_cnt = k / 64;
    for (0..n) |col| {
        var total: f32 = 0;
        for (0..g_cnt) |g| {
            var part: [32]f32 = undefined;
            for (0..32) |l| {
                const k0 = g * 64 + l;
                const k1 = k0 + 32;
                const sh: u3 = @intCast((l & 1) * 4);
                const c0 = (w[col * kh + (k0 >> 1)] >> sh) & 15;
                const c1 = (w[col * kh + (k1 >> 1)] >> sh) & 15;
                const w0 = (lut[c0] * fp8_table[s[col * ks + (k0 >> 4)]]) * gs;
                const w1 = (lut[c1] * fp8_table[s[col * ks + (k1 >> 4)]]) * gs;
                part[l] = @mulAdd(f32, bf(x[k1]), w1, @mulAdd(f32, bf(x[k0]), w0, 0));
            }
            inline for (.{ 16, 8, 4, 2, 1 }) |off| {
                var next: [32]f32 = undefined;
                for (0..32) |l| next[l] = part[l] + part[l ^ off];
                part = next;
            }
            total += part[0];
        }
        y[col] = roundBf16(total);
    }
}

fn cpuHcNorm(h: []const u16, nw: []const f32, eps: f32, out: []u16) void {
    const D: usize = 2048;
    const S: usize = 4;
    const nt: usize = D / 256;
    for (0..S) |s| {
        var total: f32 = 0;
        for (0..nt) |blk| {
            var blk_sum: f32 = 0;
            for (0..8) |warp| {
                var lane: [32]f32 = undefined;
                for (0..32) |l| {
                    const v = bf(h[s * D + blk * 256 + warp * 32 + l]);
                    lane[l] = v * v;
                }
                inline for (.{ 16, 8, 4, 2, 1 }) |off| {
                    var next: [32]f32 = undefined;
                    for (0..32) |l| next[l] = lane[l] + lane[l ^ off];
                    lane = next;
                }
                blk_sum += lane[0];
            }
            total += blk_sum;
        }
        const inv = 1.0 / @sqrt(total / @as(f32, @floatFromInt(D)) + eps);
        for (0..D) |j| {
            const idx = s * D + j;
            out[idx] = roundBf16((bf(h[idx]) * inv) * nw[idx]);
        }
    }
}

fn cpuWriteback(h: []u16, br: []const u16, inj: []const u16) void {
    const D: usize = 2048;
    for (0..4) |s| {
        const iv = bf(inj[s]);
        for (0..D) |j| {
            const idx = s * D + j;
            h[idx] = roundBf16(bf(h[idx]) + cut(bf(br[j]) * iv));
        }
    }
}

fn cpuGdn(x: []const u16, conv: []u16, state: []f32, cw: []const f32, alog: []const f32, dt: []const f32, norm: []const f32, conv_bf16: bool, norm_mid_bf16: bool, eps: f32, out: []u16) void {
    const keys: usize = 16;
    const values: usize = 32;
    const ch: usize = keys * 256 + values * 128; // 8192
    var front: [ch]f32 = undefined;
    for (0..ch) |i| {
        const sum = cw[i * 4 + 0] * bf(conv[i]) + cw[i * 4 + 1] * bf(conv[ch + i]) + cw[i * 4 + 2] * bf(conv[2 * ch + i]) + cw[i * 4 + 3] * bf(x[i]);
        front[i] = cut(silu(if (conv_bf16) cut(sum) else sum));
    }
    for (0..keys) |hd| for ([_]bool{ false, true }) |is_k| {
        const base = (if (is_k) keys else 0) * 128 + hd * 128;
        var ss: f32 = 0;
        for (0..128) |d| ss += front[base + d] * front[base + d];
        var inv = 1.0 / @sqrt(ss + 1e-6);
        if (!is_k) inv *= 1.0 / @sqrt(@as(f32, 128.0));
        for (0..128) |d| front[base + d] *= inv;
    };
    for (0..values) |hd| {
        const kh = hd / 2;
        const ap = bf(x[ch + values * 129 + hd]) + dt[hd];
        const sp = if (ap > 20.0) ap else std.math.log1p(@exp(ap));
        const decay = @exp(-@exp(alog[hd]) * sp);
        const beta = cut(sigmoid(bf(x[ch + values * 128 + hd])));
        const q = front[kh * 128 ..][0..128];
        const k = front[keys * 128 + kh * 128 ..][0..128];
        const ys = out[hd * 128 ..][0..128];
        for (0..128) |d| {
            const vd = cut(front[2 * keys * 128 + hd * 128 + d]);
            const row = state[(hd * 128 + d) * 128 ..][0..128];
            var pred: f32 = 0;
            for (0..128) |j| {
                row[j] *= decay;
                pred += row[j] * k[j];
            }
            const corr = (vd - pred) * beta;
            var y: f32 = 0;
            for (0..128) |j| {
                row[j] += k[j] * corr;
                y += row[j] * q[j];
            }
            ys[d] = roundBf16(y);
        }
        var ss: f32 = 0;
        for (0..128) |d| {
            const f = bf(ys[d]);
            ss += f * f;
        }
        const inv = 1.0 / @sqrt(ss / 128.0 + eps);
        for (0..128) |d| {
            var w = cut(bf(ys[d]) * inv) * norm[d];
            if (norm_mid_bf16) w = cut(w);
            const z = bf(x[ch + hd * 128 + d]);
            ys[d] = roundBf16(w * sigmoid(z));
        }
    }
    std.mem.copyForwards(u16, conv[0 .. 2 * ch], conv[ch .. 3 * ch]);
    @memcpy(conv[2 * ch .. 3 * ch], x[0..ch]);
}

fn reportRss(io: std.Io, a: std.mem.Allocator) void {
    const txt = std.Io.Dir.cwd().readFileAlloc(io, "/proc/self/status", a, .limited(65536)) catch return;
    defer a.free(txt);
    var it = std.mem.splitScalar(u8, txt, '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "VmRSS:") or std.mem.startsWith(u8, line, "VmSwap:")) {
            std.debug.print("MEM {s}\n", .{line});
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const tls: *volatile u8 = &bionic_tls_anchor;
    tls.* = 1;
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: fold8-vk-layer0 <model_dir> [token_id] [iters]\n", .{});
        return;
    }
    const dir = args[1];
    const token: u32 = if (args.len >= 3) try std.fmt.parseInt(u32, args[2], 10) else 760;
    const iters: usize = if (args.len >= 4) try std.fmt.parseInt(usize, args[3], 10) else 20;

    const pipes = [_]c.TfVkSpv{
        spv(&spv_hc_wb_norm, 5, 20),
        spv(&spv_q8_gemv, 5, 20),
        spv(&spv_bf16_gemv, 3, 16),
        spv(&spv_hc_up_mix, 6, 12),
        spv(&spv_gdn_front, 4, 12),
        spv(&spv_gdn_recur, 7, 20),
        spv(&spv_writeback, 3, 12),
        spv(&spv_router_route, 5, 12),
        spvMoe(&spv_moe_nvfp4, 8, 36),
        spv(&spv_swiglu, 3, 4),
        spv(&spv_shared_gua, 8, 8),
        spv(&spv_moe_combine, 3, 8),
    };
    const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse return error.VkOpenFailed;
    defer c.tf_vk_l0_close(vk);

    const t_load0 = nowNs();
    var p: cfg.Problem = .{};
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(cfg_path);
    const cfg_txt = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 24));
    defer a.free(cfg_txt);
    var mc = try cfg.parse(a, cfg_txt, &p);
    defer mc.deinit();
    var r = try reader_mod.Reader.open(a, io, dir, &mc, &p);
    defer r.close();

    const D: u32 = @intCast(mc.hidden); // 2048
    const S: u32 = @intCast(mc.streams); // 4
    const W: u32 = D * S; // 8192
    const LR: u32 = @intCast(mc.lowrank); // 256
    const CH: u32 = @intCast(mc.convWidth()); // 8192
    const VW: u32 = @intCast(mc.valueWidth()); // 4096
    const VH: u32 = @intCast(mc.value_heads); // 32
    const PW: u32 = CH + VW + 2 * VH; // 12352
    const MI: u32 = @intCast(mc.intermediate); // 512
    const NE: u32 = @intCast(mc.experts); // 256
    const TK: u32 = @intCast(mc.top_k); // 8

    const pref = "model.language_model.layers.0.";
    const centered = mc.norm_weights == .hf_gamma;

    // Load Layer 0 weights straight into mapped GPU buffers (zero CPU duplicates).
    const attn_norm = try loadF32Vec(vk, &r, pref ++ "attn_hyper_connection.hc_norm.weight", W, centered);
    const attn_down = try loadQ8(vk, &r, pref ++ "attn_hyper_connection.input_mix_weight_down.weight", LR, W);
    const attn_up = try loadQ8(vk, &r, pref ++ "attn_hyper_connection.input_mix_weight_up.weight", W, LR);
    const attn_inj = try loadBf16(vk, &r, pref ++ "attn_hyper_connection.block_inject_weight.weight", S * W);

    const w_qkv = try loadQ8(vk, &r, pref ++ "linear_attn.in_proj_qkv.weight", CH, D);
    const w_z = try loadQ8(vk, &r, pref ++ "linear_attn.in_proj_z.weight", VW, D);
    const w_b = try loadQ8(vk, &r, pref ++ "linear_attn.in_proj_b.weight", VH, D);
    const w_a = try loadQ8(vk, &r, pref ++ "linear_attn.in_proj_a.weight", VH, D);
    const w_out = try loadQ8(vk, &r, pref ++ "linear_attn.out_proj.weight", D, VW);

    const gdn_cw = try loadF32Vec(vk, &r, pref ++ "linear_attn.conv1d.weight", CH * 4, false);
    const conv_bf16 = (try r.get(pref ++ "linear_attn.conv1d.weight")).dtype == .bf16;
    const gdn_alog = try loadF32Vec(vk, &r, pref ++ "linear_attn.A_log", VH, false);
    const gdn_dt = try loadF32Vec(vk, &r, pref ++ "linear_attn.dt_bias", VH, false);
    const gdn_norm = try loadF32Vec(vk, &r, pref ++ "linear_attn.norm.weight", 128, false);
    const norm_mid_bf16 = (try r.get(pref ++ "linear_attn.norm.weight")).dtype == .bf16;

    const mlp_norm = try loadF32Vec(vk, &r, pref ++ "mlp_hyper_connection.hc_norm.weight", W, centered);
    const mlp_down = try loadQ8(vk, &r, pref ++ "mlp_hyper_connection.input_mix_weight_down.weight", LR, W);
    const mlp_up = try loadQ8(vk, &r, pref ++ "mlp_hyper_connection.input_mix_weight_up.weight", W, LR);
    const mlp_inj = try loadBf16(vk, &r, pref ++ "mlp_hyper_connection.block_inject_weight.weight", S * W);

    const w_router = try loadBf16(vk, &r, pref ++ "mlp.gate.weight", NE * D);
    const w_sgate = try loadBf16(vk, &r, pref ++ "mlp.shared_expert_gate.weight", D);
    const sh_gate = try loadQ8(vk, &r, pref ++ "mlp.shared_expert.gate_proj.weight", MI, D);
    const sh_up = try loadQ8(vk, &r, pref ++ "mlp.shared_expert.up_proj.weight", MI, D);
    const sh_down = try loadQ8(vk, &r, pref ++ "mlp.shared_expert.down_proj.weight", D, MI);

    // Scratch & state GPU buffers.
    const b_h = try VkBuf.alloc(vk, W * 2);
    const b_normed = try VkBuf.alloc(vk, W * 2);
    const b_low = try VkBuf.alloc(vk, LR * 2);
    const b_inj = try VkBuf.alloc(vk, S * 2);
    const b_mixed = try VkBuf.alloc(vk, D * 2);
    const b_gdn_in = try VkBuf.alloc(vk, PW * 2);
    const b_gdn_front = try VkBuf.alloc(vk, CH * 4);
    const b_gdn_conv = try VkBuf.alloc(vk, 3 * CH * 2);
    const b_gdn_state = try VkBuf.alloc(vk, VH * 128 * 128 * 4);
    const b_gdn_out = try VkBuf.alloc(vk, VW * 2);
    const b_branch = try VkBuf.alloc(vk, D * 2);
    const b_picks = try VkBuf.alloc(vk, (TK + 1) * 4);
    const b_wts = try VkBuf.alloc(vk, (TK + 1) * 4);
    const b_moe_gate = try VkBuf.alloc(vk, TK * MI * 2);
    const b_moe_up = try VkBuf.alloc(vk, TK * MI * 2);
    const b_moe_act = try VkBuf.alloc(vk, TK * MI * 2);
    const b_moe_ys = try VkBuf.alloc(vk, TK * D * 2);
    const b_sh_act = try VkBuf.alloc(vk, MI * 2);
    const b_mlp_out = try VkBuf.alloc(vk, D * 2);

    // 8-slot persistently mapped GPU expert arena for Layer 0 (gate+up+down packed per slot).
    const gate_w_bytes: u32 = MI * (D / 2); // 512 * 1024 = 524,288
    const up_w_bytes: u32 = MI * (D / 2);
    const down_w_bytes: u32 = D * (MI / 2); // 2048 * 256 = 524,288
    const w_stride: u32 = gate_w_bytes + up_w_bytes + down_w_bytes;
    const gate_s_bytes: u32 = MI * (D / 16); // 65,536
    const up_s_bytes: u32 = MI * (D / 16);
    const down_s_bytes: u32 = D * (MI / 16); // 65,536
    const s_stride: u32 = gate_s_bytes + up_s_bytes + down_s_bytes;

    const b_exp_w = try VkBuf.alloc(vk, TK * w_stride);
    const b_exp_s = try VkBuf.alloc(vk, TK * s_stride);
    const b_exp_gs_gate = try VkBuf.alloc(vk, TK * 4);
    const b_exp_gs_up = try VkBuf.alloc(vk, TK * 4);
    const b_exp_gs_down = try VkBuf.alloc(vk, TK * 4);
    const b_slot_map = try VkBuf.alloc(vk, (NE + 1) * 4);

    // Pre-bind all descriptor sets ONCE (zero vkUpdateDescriptorSets in hot loop).
    const s_attn_norm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, attn_norm.id, b_normed.id }, 5);
    const s_attn_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV, &[_]i32{ b_normed.id, attn_down.w.id, attn_down.s.id, attn_down.b.id, b_low.id }, 5);
    const s_attn_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, attn_inj.id, b_inj.id }, 3);
    const s_attn_up = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, attn_up.w.id, attn_up.s.id, attn_up.b.id, b_normed.id, b_mixed.id }, 6);
    const s_qkv = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV, &[_]i32{ b_mixed.id, w_qkv.w.id, w_qkv.s.id, w_qkv.b.id, b_gdn_in.id }, 5);
    const s_z = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV, &[_]i32{ b_mixed.id, w_z.w.id, w_z.s.id, w_z.b.id, b_gdn_in.id }, 5);
    const s_b = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV, &[_]i32{ b_mixed.id, w_b.w.id, w_b.s.id, w_b.b.id, b_gdn_in.id }, 5);
    const s_a = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV, &[_]i32{ b_mixed.id, w_a.w.id, w_a.s.id, w_a.b.id, b_gdn_in.id }, 5);
    const s_gdn_front = c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_FRONT, &[_]i32{ b_gdn_in.id, b_gdn_conv.id, gdn_cw.id, b_gdn_front.id }, 4);
    const s_gdn_recur = c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_RECUR, &[_]i32{ b_gdn_in.id, b_gdn_front.id, b_gdn_state.id, gdn_alog.id, gdn_dt.id, gdn_norm.id, b_gdn_out.id }, 7);
    const s_wout = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV, &[_]i32{ b_gdn_out.id, w_out.w.id, w_out.s.id, w_out.b.id, b_branch.id }, 5);
    const s_mlp_wbnorm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, mlp_norm.id, b_normed.id }, 5);
    const s_mlp_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV, &[_]i32{ b_normed.id, mlp_down.w.id, mlp_down.s.id, mlp_down.b.id, b_low.id }, 5);
    const s_mlp_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, mlp_inj.id, b_inj.id }, 3);
    const s_mlp_up = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, mlp_up.w.id, mlp_up.s.id, mlp_up.b.id, b_normed.id, b_mixed.id }, 6);
    const s_router = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_ROUTE, &[_]i32{ b_mixed.id, w_router.id, w_sgate.id, b_picks.id, b_wts.id }, 5);
    const s_moe_gate = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_NVFP4, &[_]i32{ b_mixed.id, b_exp_w.id, b_exp_s.id, b_exp_gs_gate.id, b_picks.id, b_slot_map.id, b_moe_gate.id, b_exp_w.id }, 8);
    const s_moe_up = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_NVFP4, &[_]i32{ b_mixed.id, b_exp_w.id, b_exp_s.id, b_exp_gs_up.id, b_picks.id, b_slot_map.id, b_moe_up.id, b_exp_w.id }, 8);
    const s_swiglu = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SWIGLU, &[_]i32{ b_moe_gate.id, b_moe_up.id, b_moe_act.id }, 3);
    const s_moe_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_NVFP4, &[_]i32{ b_moe_act.id, b_exp_w.id, b_exp_s.id, b_exp_gs_down.id, b_picks.id, b_slot_map.id, b_moe_ys.id, b_exp_w.id }, 8);
    const s_sh_gua = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA, &[_]i32{ b_mixed.id, sh_gate.w.id, sh_gate.s.id, sh_gate.b.id, sh_up.w.id, sh_up.s.id, sh_up.b.id, b_sh_act.id }, 8);
    const s_sh_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q8_GEMV, &[_]i32{ b_sh_act.id, sh_down.w.id, sh_down.s.id, sh_down.b.id, b_mlp_out.id }, 5);
    const s_combine = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, 3);
    const s_wb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, 3);

    // Embed `token` into h_init [4 * 2048] BF16.
    const h_init = try a.alloc(u16, W);
    defer a.free(h_init);
    {
        const emb = try r.get("model.language_model.embed_tokens.weight");
        const row_bytes = emb.bytes[@as(usize, token) * D * 2 ..][0 .. D * 2];
        for (0..S) |s| {
            for (0..D) |d| h_init[s * D + d] = std.mem.readInt(u16, row_bytes[d * 2 ..][0..2], .little);
        }
    }
    const load_ms = @as(f64, @floatFromInt(nowNs() - t_load0)) / 1e6;
    std.debug.print("M1_LOAD ms={d:.1} token={d} conv_bf16={} norm_mid_bf16={}\n", .{ load_ms, token, conv_bf16, norm_mid_bf16 });

    // Helper: run Vulkan Layer 0 (Submit 1 -> read 8 IDs + load experts -> Submit 2).
    const PcWbNorm = extern struct { hidden: u32, streams: u32, do_wb: u32, round_hf: u32, eps: f32 };
    const PcQ8 = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32 };
    const PcBf16 = extern struct { n: u32, k: u32, act: u32, streams: u32 };
    const PcUpMix = extern struct { hidden: u32, streams: u32, k: u32 };
    const PcGdnFront = extern struct { keys: u32, values: u32, conv_bf16: u32 };
    const PcGdnRecur = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32 };
    const PcRouter = extern struct { k: u32, experts: u32, topk: u32 };
    const PcMoe = extern struct { slots: u32, n: u32, k: u32, repeat: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 = 0xffffffff };
    const PcSwiglu = extern struct { count: u32 };
    const PcShGua = extern struct { n: u32, k: u32 };
    const PcComb = extern struct { hidden: u32, topk: u32 };
    const PcWb = extern struct { hidden: u32, streams: u32, round_hf: u32 };

    // Initialize Vulkan state to 0, copy h_init.
    @memcpy(b_h.asU16(), h_init);
    @memset(b_gdn_conv.asU16(), 0);
    @memset(b_gdn_state.asF32(), 0);

    var s1_ns: u64 = 0;
    var io_ns: u64 = 0;
    var s2_ns: u64 = 0;
    var name_buf: [160]u8 = undefined;

    for (0..iters + 1) |it| {
        if (it == 1) {
            // Reset state after step 0 (step 0 is verified against CPU; steps 1..iters measure warm loop!).
            s1_ns = 0;
            io_ns = 0;
            s2_ns = 0;
        }
        if (it > 0) @memcpy(b_h.asU16(), h_init);

        // --- SUBMIT 1: Attn HC -> GDN -> w_out -> MLP Wb+Norm -> MLP HC -> Router+Route ---
        const t0 = nowNs();
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        const pc_an: PcWbNorm = .{ .hidden = D, .streams = S, .do_wb = 0, .round_hf = 1, .eps = mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, s_attn_norm, &pc_an, @sizeOf(PcWbNorm), 1, 1, 1);
        const pc_ad: PcQ8 = .{ .n = LR, .k = W, .out_off = 0, .act = 1, .streams = S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q8_GEMV, s_attn_down, &pc_ad, @sizeOf(PcQ8), (LR + 15) / 16, 1, 1);
        const pc_ai: PcBf16 = .{ .n = S, .k = W, .act = 2, .streams = S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, s_attn_inj, &pc_ai, @sizeOf(PcBf16), S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = D, .streams = S, .k = LR };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX, s_attn_up, &pc_au, @sizeOf(PcUpMix), (D + 1) / 2, 1, 1);

        const pc_qkv: PcQ8 = .{ .n = CH, .k = D, .out_off = 0, .act = 0, .streams = S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q8_GEMV, s_qkv, &pc_qkv, @sizeOf(PcQ8), (CH + 15) / 16, 1, 1);
        const pc_z: PcQ8 = .{ .n = VW, .k = D, .out_off = CH, .act = 0, .streams = S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q8_GEMV, s_z, &pc_z, @sizeOf(PcQ8), (VW + 15) / 16, 1, 1);
        const pc_b: PcQ8 = .{ .n = VH, .k = D, .out_off = CH + VW, .act = 0, .streams = S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q8_GEMV, s_b, &pc_b, @sizeOf(PcQ8), (VH + 15) / 16, 1, 1);
        const pc_a: PcQ8 = .{ .n = VH, .k = D, .out_off = CH + VW + VH, .act = 0, .streams = S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q8_GEMV, s_a, &pc_a, @sizeOf(PcQ8), (VH + 15) / 16, 1, 1);
        c.tf_vk_l0_barrier(vk);

        const pc_gf: PcGdnFront = .{ .keys = @intCast(mc.key_heads), .values = VH, .conv_bf16 = @intFromBool(conv_bf16) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT, s_gdn_front, &pc_gf, @sizeOf(PcGdnFront), CH / 128, 1, 1);
        const pc_gr: PcGdnRecur = .{ .keys = @intCast(mc.key_heads), .values = VH, .gate_sig = @intFromBool(mc.gate == .sigmoid), .norm_mid = @intFromBool(norm_mid_bf16), .eps = mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR, s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecur), VH, 1, 1);

        const pc_wo: PcQ8 = .{ .n = D, .k = VW, .out_off = 0, .act = 0, .streams = S };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q8_GEMV, s_wout, &pc_wo, @sizeOf(PcQ8), (D + 15) / 16, 1, 1);

        const pc_mn: PcWbNorm = .{ .hidden = D, .streams = S, .do_wb = 1, .round_hf = 1, .eps = mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM, s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNorm), 1, 1, 1);
        const pc_md: PcQ8 = .{ .n = LR, .k = W, .out_off = 0, .act = 1, .streams = S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q8_GEMV, s_mlp_down, &pc_md, @sizeOf(PcQ8), (LR + 15) / 16, 1, 1);
        const pc_mi: PcBf16 = .{ .n = S, .k = W, .act = 2, .streams = S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, s_mlp_inj, &pc_mi, @sizeOf(PcBf16), S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = D, .streams = S, .k = LR };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX, s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (D + 1) / 2, 1, 1);

        const pc_rt: PcRouter = .{ .k = D, .experts = NE, .topk = TK };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_ROUTE, s_router, &pc_rt, @sizeOf(PcRouter), 1, 1, 1);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
        const t1 = nowNs();

        // --- HOST SYNC: read 8 routed expert IDs & load into persistently mapped GPU slot buffers ---
        const picks = b_picks.asU32()[0..TK];
        if (it == 0) {
            const smap = b_slot_map.asU32();
            @memset(smap, 0xffff_ffff);
            for (picks, 0..) |eid, sl| {
                smap[eid] = @intCast(sl);
                const projs = [_]struct { name: []const u8, w_off: u32, s_off: u32, gs_buf: VkBuf }{
                    .{ .name = "gate_proj", .w_off = 0, .s_off = 0, .gs_buf = b_exp_gs_gate },
                    .{ .name = "up_proj", .w_off = gate_w_bytes, .s_off = gate_s_bytes, .gs_buf = b_exp_gs_up },
                    .{ .name = "down_proj", .w_off = gate_w_bytes + up_w_bytes, .s_off = gate_s_bytes + up_s_bytes, .gs_buf = b_exp_gs_down },
                };
                for (projs) |pr| {
                    const tw = try r.get(try std.fmt.bufPrint(&name_buf, "{s}mlp.experts.{d}.{s}.weight", .{ pref, eid, pr.name }));
                    const ts = try r.get(try std.fmt.bufPrint(&name_buf, "{s}mlp.experts.{d}.{s}.weight_scale", .{ pref, eid, pr.name }));
                    const tg = try r.get(try std.fmt.bufPrint(&name_buf, "{s}mlp.experts.{d}.{s}.weight_scale_2", .{ pref, eid, pr.name }));
                    @memcpy(b_exp_w.ptr[sl * w_stride + pr.w_off ..][0..tw.bytes.len], tw.bytes);
                    @memcpy(b_exp_s.ptr[sl * s_stride + pr.s_off ..][0..ts.bytes.len], ts.bytes);
                    pr.gs_buf.asF32()[sl] = @bitCast(std.mem.readInt(u32, tg.bytes[0..4], .little));
                }
            }
        }
        const t2 = nowNs();

        // --- SUBMIT 2: Pooled NVFP4 gate/up -> SwiGLU -> down + Shared expert -> Combine -> Writeback ---
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        const pc_mg: PcMoe = .{ .slots = TK, .n = MI, .k = D, .repeat = TK, .w_stride = w_stride, .s_stride = s_stride, .w_off = 0, .s_off = 0 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_NVFP4, s_moe_gate, &pc_mg, @sizeOf(PcMoe), (MI + 3) / 4, TK, 1);
        const pc_mu2: PcMoe = .{ .slots = TK, .n = MI, .k = D, .repeat = TK, .w_stride = w_stride, .s_stride = s_stride, .w_off = gate_w_bytes, .s_off = gate_s_bytes };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_NVFP4, s_moe_up, &pc_mu2, @sizeOf(PcMoe), (MI + 3) / 4, TK, 1);
        const pc_sg: PcShGua = .{ .n = MI, .k = D };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_SHARED_GUA, s_sh_gua, &pc_sg, @sizeOf(PcShGua), (MI + 7) / 8, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_sw: PcSwiglu = .{ .count = TK * MI };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_SWIGLU, s_swiglu, &pc_sw, @sizeOf(PcSwiglu), (TK * MI + 127) / 128, 1, 1);
        const pc_sd: PcQ8 = .{ .n = D, .k = MI, .out_off = 0, .act = 0, .streams = S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q8_GEMV, s_sh_down, &pc_sd, @sizeOf(PcQ8), (D + 15) / 16, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_md2: PcMoe = .{ .slots = TK, .n = D, .k = MI, .repeat = 1, .w_stride = w_stride, .s_stride = s_stride, .w_off = gate_w_bytes + up_w_bytes, .s_off = gate_s_bytes + up_s_bytes };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_NVFP4, s_moe_down, &pc_md2, @sizeOf(PcMoe), (D + 3) / 4, TK, 1);
        const pc_cb: PcComb = .{ .hidden = D, .topk = TK };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE, s_combine, &pc_cb, @sizeOf(PcComb), D / 128, 1, 1);
        const pc_wb: PcWb = .{ .hidden = D, .streams = S, .round_hf = 1 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK, s_wb, &pc_wb, @sizeOf(PcWb), D / 128, S, 1);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
        const t3 = nowNs();

        if (it == 0) {
            // Exactness verification against Fold8 CPU on step 0!
            const h_vk = try a.dupe(u16, b_h.asU16());
            defer a.free(h_vk);
            const conv_vk = try a.dupe(u16, b_gdn_conv.asU16());
            defer a.free(conv_vk);
            const state_vk = try a.dupe(f32, b_gdn_state.asF32());
            defer a.free(state_vk);
            const picks_vk = try a.dupe(u32, picks);
            defer a.free(picks_vk);

            const t_cpu0 = nowNs();
            const h_cpu = try a.dupe(u16, h_init);
            defer a.free(h_cpu);
            const conv_cpu = try a.alloc(u16, 3 * CH);
            defer a.free(conv_cpu);
            @memset(conv_cpu, 0);
            const state_cpu = try a.alloc(f32, VH * 128 * 128);
            defer a.free(state_cpu);
            @memset(state_cpu, 0);

            var normed_c: [8192]u16 = undefined;
            var low_c: [256]u16 = undefined;
            var inj_c: [4]u16 = undefined;
            var up_c: [8192]u16 = undefined;
            var mixed_c: [2048]u16 = undefined;
            const gdn_in_c = try a.alloc(u16, PW);
            defer a.free(gdn_in_c);
            var gdn_out_c: [4096]u16 = undefined;
            var br_c: [2048]u16 = undefined;

            // Attn HC
            cpuHcNorm(h_cpu, attn_norm.asF32(), mc.eps, &normed_c);
            cpuQ8Gemv(&normed_c, attn_down, &low_c);
            for (&low_c) |*v| v.* = roundBf16(silu(cut(bf(v.*) / 4.0)));
            cpuBf16Gemv(&normed_c, attn_inj.asU16(), S, W, &inj_c);
            for (&inj_c) |*v| v.* = roundBf16(2.0 * cut(sigmoid(cut(bf(v.*) / 4.0))));
            cpuQ8Gemv(&low_c, attn_up, &up_c);
            for (0..D) |j| {
                var tot: f32 = 0;
                for (0..S) |s| tot += cut(cut(sigmoid(bf(up_c[s * D + j]))) * bf(normed_c[s * D + j]));
                mixed_c[j] = roundBf16(tot / 4.0);
            }
            // GDN
            cpuQ8Gemv(&mixed_c, w_qkv, gdn_in_c[0..CH]);
            cpuQ8Gemv(&mixed_c, w_z, gdn_in_c[CH .. CH + VW]);
            cpuQ8Gemv(&mixed_c, w_b, gdn_in_c[CH + VW .. CH + VW + VH]);
            cpuQ8Gemv(&mixed_c, w_a, gdn_in_c[CH + VW + VH .. PW]);
            cpuGdn(gdn_in_c, conv_cpu, state_cpu, gdn_cw.asF32(), gdn_alog.asF32(), gdn_dt.asF32(), gdn_norm.asF32(), conv_bf16, norm_mid_bf16, mc.eps, &gdn_out_c);
            cpuQ8Gemv(&gdn_out_c, w_out, &br_c);
            cpuWriteback(h_cpu, &br_c, &inj_c);

            // MLP HC
            cpuHcNorm(h_cpu, mlp_norm.asF32(), mc.eps, &normed_c);
            cpuQ8Gemv(&normed_c, mlp_down, &low_c);
            for (&low_c) |*v| v.* = roundBf16(silu(cut(bf(v.*) / 4.0)));
            cpuBf16Gemv(&normed_c, mlp_inj.asU16(), S, W, &inj_c);
            for (&inj_c) |*v| v.* = roundBf16(2.0 * cut(sigmoid(cut(bf(v.*) / 4.0))));
            cpuQ8Gemv(&low_c, mlp_up, &up_c);
            for (0..D) |j| {
                var tot: f32 = 0;
                for (0..S) |s| tot += cut(cut(sigmoid(bf(up_c[s * D + j]))) * bf(normed_c[s * D + j]));
                mixed_c[j] = roundBf16(tot / 4.0);
            }
            // Router + Route
            var rlog: [257]f32 = undefined;
            const rw = w_router.asU16();
            const gw = w_sgate.asU16();
            for (0..NE + 1) |col| {
                var part: [32]f32 = @splat(0);
                for (0..32) |l| {
                    var k = l;
                    while (k < D) : (k += 32) {
                        const wv = if (col < NE) bf(rw[col * D + k]) else bf(gw[k]);
                        part[l] = @mulAdd(f32, bf(mixed_c[k]), wv, part[l]);
                    }
                }
                inline for (.{ 16, 8, 4, 2, 1 }) |off| {
                    var next: [32]f32 = undefined;
                    for (0..32) |l| next[l] = part[l] + part[l ^ off];
                    part = next;
                }
                rlog[col] = part[0];
            }
            var taken: [256]bool = @splat(false);
            var picks_cpu: [8]u32 = undefined;
            var wts_cpu: [9]f32 = undefined;
            var top_v: f32 = 0;
            var ex_sum: f32 = 0;
            var ex: [8]f32 = undefined;
            for (0..TK) |t| {
                var bv: f32 = -std.math.inf(f32);
                var bi: usize = std.math.maxInt(usize);
                for (0..NE) |i| if (!taken[i] and (rlog[i] > bv or (rlog[i] == bv and i < bi))) {
                    bv = rlog[i];
                    bi = i;
                };
                taken[bi] = true;
                picks_cpu[t] = @intCast(bi);
                if (t == 0) top_v = bv;
                ex[t] = @exp(bv - top_v);
                ex_sum += ex[t];
            }
            for (0..TK) |t| wts_cpu[t] = cut(ex[t] / ex_sum);
            wts_cpu[TK] = cut(sigmoid(cut(rlog[NE])));

            // Routed experts + shared expert + combine + writeback
            var ys_c: [8][2048]u16 = undefined;
            var eg: [512]u16 = undefined;
            var eu: [512]u16 = undefined;
            var ea: [512]u16 = undefined;
            for (0..TK) |sl| {
                const ew = b_exp_w.ptr[sl * w_stride ..][0..w_stride];
                const es = b_exp_s.ptr[sl * s_stride ..][0..s_stride];
                cpuNvfp4Gemv(&mixed_c, ew[0..gate_w_bytes], es[0..gate_s_bytes], b_exp_gs_gate.asF32()[sl], MI, D, &eg);
                cpuNvfp4Gemv(&mixed_c, ew[gate_w_bytes..][0..up_w_bytes], es[gate_s_bytes..][0..up_s_bytes], b_exp_gs_up.asF32()[sl], MI, D, &eu);
                for (0..MI) |i| ea[i] = roundBf16(cut(silu(bf(eg[i]))) * bf(eu[i]));
                cpuNvfp4Gemv(&ea, ew[gate_w_bytes + up_w_bytes ..][0..down_w_bytes], es[gate_s_bytes + up_s_bytes ..][0..down_s_bytes], b_exp_gs_down.asF32()[sl], D, MI, &ys_c[sl]);
            }
            cpuQ8Gemv(&mixed_c, sh_gate, &eg);
            cpuQ8Gemv(&mixed_c, sh_up, &eu);
            for (0..MI) |i| ea[i] = roundBf16(cut(silu(bf(eg[i]))) * bf(eu[i]));
            var sh_out: [2048]u16 = undefined;
            cpuQ8Gemv(&ea, sh_down, &sh_out);
            var comb_c: [2048]u16 = undefined;
            for (0..D) |d| {
                var acc: f32 = 0;
                for (0..TK) |sl| acc = @mulAdd(f32, bf(ys_c[sl][d]), wts_cpu[sl], acc);
                acc = @mulAdd(f32, bf(sh_out[d]), wts_cpu[TK], acc);
                comb_c[d] = roundBf16(acc);
            }
            cpuWriteback(h_cpu, &comb_c, &inj_c);
            const cpu_ms = @as(f64, @floatFromInt(nowNs() - t_cpu0)) / 1e6;

            // Compare exact BF16 words + max_abs / max_rel + SHA-256 determinism hash!
            var h_diff: usize = 0;
            var h_max_ulp: u32 = 0;
            var h_max_abs: f32 = 0;
            var h_max_rel: f32 = 0;
            var printed: usize = 0;
            for (h_vk, h_cpu, 0..) |a1, b1, idx| if (a1 != b1) {
                h_diff += 1;
                const d_u: u32 = if (a1 > b1) a1 - b1 else b1 - a1;
                h_max_ulp = @max(h_max_ulp, d_u);
                const fa = bf(a1);
                const fb = bf(b1);
                const ae = @abs(fa - fb);
                h_max_abs = @max(h_max_abs, ae);
                const denom = @max(@abs(fb), 1e-6);
                h_max_rel = @max(h_max_rel, ae / denom);
                if (printed < 5) {
                    std.debug.print("  H_DIFF[{d}] vk=0x{x:0>4}({e:.3}) cpu=0x{x:0>4}({e:.3}) ulp={d}\n", .{ idx, a1, fa, b1, fb, d_u });
                    printed += 1;
                }
            };
            var h_hash: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(h_vk), &h_hash, .{});
            var st_hash: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(state_vk), &st_hash, .{});
            var conv_diff: usize = 0;
            for (conv_vk, conv_cpu) |a1, b1| if (a1 != b1) {
                conv_diff += 1;
            };
            var st_diff: usize = 0;
            var st_max_err: f32 = 0;
            for (0..VH) |head| {
                for (0..128) |d_i| {
                    for (0..128) |j_i| {
                        const a1 = state_vk[(head * 128 + j_i) * 128 + d_i];
                        const b1 = state_cpu[(head * 128 + d_i) * 128 + j_i];
                        if (a1 != b1) {
                            st_diff += 1;
                            st_max_err = @max(st_max_err, @abs(a1 - b1));
                        }
                    }
                }
            }
            const picks_match = std.mem.eql(u32, picks_vk, &picks_cpu);
            std.debug.print("M1_EXACT picks_match={} picks_vk={any} h_match={d}/{d} (diff={d} max_ulp={d} max_abs={e:.3} max_rel={e:.3}) conv_diff={d} state_diff={d} (max_abs={e:.3}) cpu_1t_ms={d:.2}\n", .{
                picks_match, picks_vk, W - h_diff, W, h_diff, h_max_ulp, h_max_abs, h_max_rel, conv_diff, st_diff, st_max_err, cpu_ms,
            });
            std.debug.print("M1_HASH h_out={x} state={x}\n", .{ h_hash[0..8], st_hash[0..8] });
        } else {
            s1_ns += t1 - t0;
            io_ns += t2 - t1;
            s2_ns += t3 - t2;
        }
    }

    const n_f: f64 = @floatFromInt(iters);
    const s1_ms = @as(f64, @floatFromInt(s1_ns)) / 1e6 / n_f;
    const io_ms = @as(f64, @floatFromInt(io_ns)) / 1e6 / n_f;
    const s2_ms = @as(f64, @floatFromInt(s2_ns)) / 1e6 / n_f;
    const tot_ms = s1_ms + io_ms + s2_ms;
    std.debug.print("M1_SPEED iters={d} gpu_total_ms={d:.3} (submit1_ms={d:.3} io_ms={d:.3} submit2_ms={d:.3}) est_40L_ms={d:.1} est_tok_s={d:.2}\n", .{
        iters, tot_ms, s1_ms, io_ms, s2_ms, tot_ms * 40.0, 1000.0 / (tot_ms * 40.0),
    });
    // Measure empty submit+wait round-trip on Adreno 840 (50 iterations).
    const te0 = nowNs();
    for (0..50) |_| {
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
    }
    const empty_rt_ms = @as(f64, @floatFromInt(nowNs() - te0)) / 1e6 / 50.0;
    std.debug.print("M1_EMPTY_RT iters=50 mean_ms={d:.3} (80_per_tok_ms={d:.1})\n", .{ empty_rt_ms, empty_rt_ms * 80.0 });
    reportRss(io, a);
}
