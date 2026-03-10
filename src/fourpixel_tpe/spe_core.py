"""fourpixel_tpe.spe_core

核心：SPE (3-pixel/4-pixel) 加/解密。

修正說明：
1. 針對區塊像素數無法被 3 或 4 整除的情況（如圖像邊緣），新增「重疊加密 (Overlap)」機制，確保所有像素皆被加密。
2. 移除 4-pixel 核心中對輸入範圍的強制限制，以支援 int16 格式的重疊運算。
"""

import numpy as np

# --- SPE (3-pixel) 加密核心 ---
def encrypt_block_3pixel(block, key):
    a, b, c = block.astype(np.int32)
    d = 255
    s = a + b + c
    a_p, b_p, c_p = 0, 0, 0
    try:
        if 0 < s < d:
            divisor_ac1 = a + c + 1
            if divisor_ac1 == 0:
                a_p, b_p, c_p = a, b, c
            else:
                a_p = (a + key) % divisor_ac1
                divisor_b1 = s - a_p + 1
                if divisor_b1 == 0:
                    b_p = b
                    c_p = s - a_p - b_p
                else:
                    b_p = (b + key) % divisor_b1
                    c_p = s - a_p - b_p
        elif d <= s <= 2 * d:
            term_ac = a + c
            if term_ac < d:
                divisor_ap2a = term_ac + 1
                if divisor_ap2a == 0:
                    a_p = a
                else:
                    a_p = (a + key) % divisor_ap2a
            else:
                divisor_ap2b = (2 * d - term_ac + 1)
                if divisor_ap2b == 0:
                    a_p = a
                else:
                    a_p = (term_ac - d) + ((d - a + key) % divisor_ap2b)

            term_sa = s - a_p
            if term_sa < d:
                divisor_bp2a = term_sa + 1
                if divisor_bp2a == 0:
                    b_p = b
                else:
                    b_p = (b + key) % divisor_bp2a
            else:
                divisor_bp2b = (2 * d - term_sa + 1)
                if divisor_bp2b == 0:
                    b_p = b
                else:
                    b_p = d - ((d - b + key) % divisor_bp2b)
            c_p = s - a_p - b_p
        elif s > 2 * d:
            term_ab = a + b
            divisor_ap3 = (2 * d - term_ab + 1)
            if divisor_ap3 == 0:
                a_p, b_p, c_p = a, b, c
            else:
                a_p = (term_ab - d) + ((d - a + key) % divisor_ap3)
                term_sa_3 = s - a_p
                divisor_bp3 = (2 * d - term_sa_3 + 1)
                if divisor_bp3 == 0:
                    b_p = b
                    c_p = s - a_p - b_p
                else:
                    b_p = d - ((d - c + key) % divisor_bp3)
                    c_p = s - a_p - b_p
        else:
            a_p, b_p, c_p = a, b, c
    except Exception:
        a_p, b_p, c_p = a, b, c
    return np.array([max(0, min(255, a_p)), max(0, min(255, b_p)), max(0, min(255, c_p))], dtype=np.uint8)


# --- SPE (3-pixel) 解密核心 ---
def decrypt_block_3pixel(block_enc, key):
    a_p, b_p, c_p = block_enc.astype(np.int32)
    d = 255
    s = a_p + b_p + c_p
    a, b, c = 0, 0, 0
    try:
        if 0 < s < d:
            b = -1
            divisor_b = s - a_p + 1
            if divisor_b != 0:
                for Kb in range(256):
                    temp_b = (divisor_b) * Kb + b_p - key
                    if 0 <= temp_b <= 255:
                        b = temp_b
                        break
            if b == -1:
                b = b_p 

            a = -1
            divisor_a = s - b + 1
            if divisor_a != 0:
                for Ka in range(256):
                    temp_a = (divisor_a) * Ka + a_p - key
                    if 0 <= temp_a <= 255:
                        a = temp_a
                        break
            if a == -1:
                a = a_p
            c = s - a - b
        elif d <= s <= 2 * d:
            b = -1
            term_sa = s - a_p
            divisor_b1 = term_sa + 1
            divisor_b2 = 2 * d - term_sa + 1
            for K in range(256):
                temp_b = -1
                if term_sa < d:
                    if divisor_b1 != 0:
                        temp_b = divisor_b1 * K + b_p - key
                    else:
                        temp_b = b_p
                        break
                else:
                    if divisor_b2 != 0:
                        temp_b = key + b_p - divisor_b2 * K
                    else:
                        temp_b = b_p
                        break
                if 0 <= temp_b <= 255:
                    b = temp_b
                    break
            if b == -1:
                b = b_p

            a = -1
            term_sb = s - b
            divisor_a1 = term_sb + 1
            divisor_a2 = 2 * d - term_sb + 1
            for K in range(256):
                temp_a = -1
                if term_sb < d:
                    if divisor_a1 != 0:
                        temp_a = divisor_a1 * K + a_p - key
                    else:
                        temp_a = a_p
                        break
                else:
                    if divisor_a2 != 0:
                        temp_a = (key - a_p + term_sb) - divisor_a2 * K
                    else:
                        temp_a = a_p
                        break
                if 0 <= temp_a <= 255:
                    a = temp_a
                    break
            if a == -1:
                a = a_p
            c = s - a - b
        elif s > 2 * d:
            c = -1
            term_sa_3 = s - a_p
            divisor_c3 = 2 * d - term_sa_3 + 1
            for K in range(256):
                temp_c = -1
                if divisor_c3 != 0:
                    temp_c = key + b_p - divisor_c3 * K
                else:
                    temp_c = c_p
                    break
                if 0 <= temp_c <= 255:
                    c = temp_c
                    break
            if c == -1:
                c = c_p

            a = -1
            term_sc = s - c
            divisor_a3 = 2 * d - term_sc + 1
            for K in range(256):
                temp_a = -1
                if divisor_a3 != 0:
                    temp_a = (key - a_p + term_sc) - divisor_a3 * K
                else:
                    temp_a = a_p
                    break
                if 0 <= temp_a <= 255:
                    a = temp_a
                    break
            if a == -1:
                a = a_p
            b = s - a - c
        else:
            a, b, c = a_p, b_p, c_p
    except Exception:
        a, b, c = a_p, b_p, c_p
    return np.array([max(0, min(255, a)), max(0, min(255, b)), max(0, min(255, c))], dtype=np.uint8)


# --- SPE (4-pixel) 亂數與微擾輔助 ---
def _splitmix64(x: int) -> int:
    z = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return z & 0xFFFFFFFFFFFFFFFF


def _group_seed(block_key: int, block_index: int, group_index: int, stream_id: int = 0) -> int:
    base = (
        (int(block_key) & 0xFF)
        | ((int(block_index) & 0xFFFFFFFF) << 8)
        | ((int(group_index) & 0xFFFFFFFF) << 40)
        | ((int(stream_id) & 0xFFFF) << 24)
    )
    return _splitmix64(base ^ 0xA24BAED4963EE407)


def _draw_unbiased_mod(modulus: int, seed: int) -> int:
    m = int(modulus)
    if m <= 1:
        return 0
    if m > (1 << 32):
        raise ValueError(f"modulus too large for 32-bit rejection sampling: {m}")
    limit = (1 << 32) - ((1 << 32) % m)
    state = int(seed) & 0xFFFFFFFFFFFFFFFF
    while True:
        state = _splitmix64(state)
        cand = state & 0xFFFFFFFF
        if cand < limit:
            return int(cand % m)


def _pair_indices_for_extreme(block_key: int, block_index: int, group_index: int) -> tuple[int, int]:
    seed = _group_seed(block_key, block_index, group_index, stream_id=0xEE)
    return (0, 1) if (seed & 1) == 0 else (2, 3)


def _apply_extreme_sum_balanced_perturb(
    group: np.ndarray,
    block_key: int,
    block_index: int,
    group_index: int,
) -> np.ndarray:
    """Detect extreme groups and apply reversible pair-balanced perturbation.

    - all-0 group:   (0,0,0,0) -> (1,-1,0,0) or (0,0,1,-1)
    - all-255 group: (255,255,255,255) -> (254,256,255,255) or (255,255,254,256)

    The perturbation is sum-balanced and intentionally uses out-of-range sentinel
    values (-1 / 256) so it can be detected and exactly reverted after decrypt.
    """
    g = np.asarray(group, dtype=np.int64).copy()
    i, j = _pair_indices_for_extreme(block_key, block_index, group_index)

    if np.all(g == 0):
        g[i] += 1
        g[j] -= 1
    elif np.all(g == 255):
        g[i] -= 1
        g[j] += 1
    return g


def _undo_extreme_sum_balanced_perturb(
    group: np.ndarray,
    block_key: int,
    block_index: int,
    group_index: int,
) -> np.ndarray:
    g = np.asarray(group, dtype=np.int64).copy()
    i, j = _pair_indices_for_extreme(block_key, block_index, group_index)

    # Only touched groups can contain out-of-range sentinels.
    if np.all((0 <= g) & (g <= 255)):
        return g

    if g[i] == 1 and g[j] == -1:
        g[i] = 0
        g[j] = 0
    elif g[i] == 254 and g[j] == 256:
        g[i] = 255
        g[j] = 255
    return g


def _case_layout_for_group(a: int, b: int, c: int, d_val: int, e: int = 256) -> tuple[int, int, int, int]:
    s = int(a + b + c + d_val)
    if 0 <= s < e:
        case_id = 1
        s1 = int(a + b)
    elif e <= s <= 2 * e:
        case_id = 2
        s1 = int(a + b)
    elif 2 * e < s <= 3 * e:
        case_id = 3
        s1 = int(a + c)
    else:
        case_id = 4
        s1 = int(b + c)
    s2 = int(s - s1)
    return case_id, s, s1, s2


def _modulus_from_partial_sum(partial_sum: int, e: int = 256) -> int:
    v = int(partial_sum)
    if v < e:
        m = v + 1
    else:
        m = 2 * e - v + 1
    return max(1, int(m))


def _derive_group_pair_keys(
    m1: int,
    m2: int,
    block_key: int,
    block_index: int,
    group_index: int,
) -> tuple[int, int]:
    seed1 = _group_seed(block_key, block_index, group_index, stream_id=0x11)
    seed2 = _group_seed(block_key, block_index, group_index, stream_id=0x22)
    r1 = _draw_unbiased_mod(m1, seed1)
    r2 = _draw_unbiased_mod(m2, seed2)
    return r1, r2


# --- SPE (4-pixel) 加密核心（branch-heavy scalar，供對照/驗證） ---
def encrypt_block_4pixel(block, key, *, r_pair: tuple[int, int] | None = None):
    """Encrypt one 4-pixel group.

    Parameters
    ----------
    block:
        1-D array-like with length 4.
    key:
        legacy single-key input.
    r_pair:
        optional (r1, r2). If None, fallback to (key, key) for compatibility.
    """
    if not isinstance(block, np.ndarray):
        block = np.array(block)
    if block.size != 4:
        return block.astype(np.int64)

    a, b, c, d_val = block.astype(np.int64)
    if r_pair is None:
        r1 = int(key)
        r2 = int(key)
    else:
        r1 = int(r_pair[0])
        r2 = int(r_pair[1])
    e = 256
    a_, b_, c_, d_ = a, b, c, d_val

    try:
        s = a + b + c + d_val
        if 0 <= s < e:
            s1 = a + b
            divisor1 = s1 + 1
            a_ = (a + r1) % divisor1
            b_ = s1 - a_
            s2 = s - s1
            divisor2 = s2 + 1
            c_ = (c + r2) % divisor2
            d_ = s - a_ - b_ - c_
        elif e <= s <= 2 * e:
            s1 = a + b
            if s1 < e:
                a_ = (a + r1) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                a_ = (s1 - e) + ((e - a + r1) % divisor1b)
            b_ = s1 - a_
            s2 = s - s1
            if s2 < e:
                c_ = (c + r2) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                c_ = e - ((e - c + r2) % divisor2b)
            d_ = s - a_ - b_ - c_
        elif 2 * e < s <= 3 * e:
            s1 = a + c
            if s1 < e:
                a_ = (a + r1) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                a_ = (s1 - e) + ((e - a + r1) % divisor1b)
            c_ = s1 - a_
            s2 = s - s1
            if s2 < e:
                b_ = (b + r2) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                b_ = e - ((e - b + r2) % divisor2b)
            d_ = s - a_ - b_ - c_
        else:
            s1 = b + c
            if s1 < e:
                b_ = (b + r1) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                b_ = (s1 - e) + ((e - b + r1) % divisor1b)
            c_ = s1 - b_
            s2 = s - s1
            if s2 < e:
                a_ = (a + r2) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                a_ = e - ((e - a + r2) % divisor2b)
            d_ = s - a_ - b_ - c_
    except Exception:
        pass

    return np.array([a_, b_, c_, d_], dtype=np.int64)


# --- SPE (4-pixel) 解密核心（branch-heavy scalar，供對照/驗證） ---
def decrypt_block_4pixel(block_enc_int, key, *, r_pair: tuple[int, int] | None = None):
    if not isinstance(block_enc_int, np.ndarray):
        block_enc_int = np.array(block_enc_int)
    if block_enc_int.size != 4:
        return np.clip(block_enc_int, 0, 255).astype(np.uint8)

    a_, b_, c_, d_ = block_enc_int.astype(np.int64)
    if r_pair is None:
        r1 = int(key)
        r2 = int(key)
    else:
        r1 = int(r_pair[0])
        r2 = int(r_pair[1])
    e = 256
    a, b, c, d = a_, b_, c_, d_

    try:
        s = a_ + b_ + c_ + d_
        if 0 <= s < e:
            s1 = a_ + b_
            a = (a_ - r1) % (s1 + 1)
            b = s1 - a
            s2 = s - s1
            c = (c_ - r2) % (s2 + 1)
            d = s - a - b - c
        elif e <= s <= 2 * e:
            s1 = a_ + b_
            if s1 < e:
                a = (a_ - r1) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                a = e - ((a_ - s1 + e - r1) % divisor1b)
            b = s1 - a
            s2 = s - s1
            if s2 < e:
                c = (c_ - r2) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                c = e - ((e - c_ - r2) % divisor2b)
            d = s - a - b - c
        elif 2 * e < s <= 3 * e:
            s1 = a_ + c_
            if s1 < e:
                a = (a_ - r1) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                a = e - ((a_ - s1 + e - r1) % divisor1b)
            c = s1 - a
            s2 = s - s1
            if s2 < e:
                b = (b_ - r2) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                b = e - ((e - b_ - r2) % divisor2b)
            d = s - a - b - c
        else:
            s1 = b_ + c_
            if s1 < e:
                b = (b_ - r1) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                b = e - ((b_ - s1 + e - r1) % divisor1b)
            c = s1 - b
            s2 = s - s1
            if s2 < e:
                a = (a_ - r2) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                a = e - ((e - a_ - r2) % divisor2b)
            d = s - a - b - c
    except Exception:
        pass

    return np.array([a, b, c, d], dtype=np.int64)


def _encrypt_groups4_branch_reduced(
    groups: np.ndarray,
    block_key: int,
    block_index: int,
    *,
    group_offset: int = 0,
) -> np.ndarray:
    if groups.size == 0:
        return groups.astype(np.int64, copy=True)
    g = groups.astype(np.int64, copy=False)
    a = g[:, 0]
    b = g[:, 1]
    c = g[:, 2]
    d = g[:, 3]
    e = 256

    s = a + b + c + d
    c1 = (s >= 0) & (s < e)
    c2 = (s >= e) & (s <= 2 * e)
    c3 = (s > 2 * e) & (s <= 3 * e)
    c4 = ~(c1 | c2 | c3)

    s1 = np.empty_like(s)
    s1[c1 | c2] = a[c1 | c2] + b[c1 | c2]
    s1[c3] = a[c3] + c[c3]
    s1[c4] = b[c4] + c[c4]
    s2 = s - s1

    m1 = np.maximum(1, np.where(s1 < e, s1 + 1, 2 * e - s1 + 1)).astype(np.int64)
    m2 = np.maximum(1, np.where(s2 < e, s2 + 1, 2 * e - s2 + 1)).astype(np.int64)

    r1 = np.empty_like(s, dtype=np.int64)
    r2 = np.empty_like(s, dtype=np.int64)
    for i in range(s.shape[0]):
        rr1, rr2 = _derive_group_pair_keys(
            int(m1[i]),
            int(m2[i]),
            int(block_key),
            int(block_index),
            int(group_offset + i),
        )
        r1[i] = rr1
        r2[i] = rr2

    out_a = a.copy()
    out_b = b.copy()
    out_c = c.copy()
    out_d = d.copy()

    low1 = s1 < e
    low2 = s2 < e
    den1_high = np.maximum(1, 2 * e - s1 + 1)
    den2_high = np.maximum(1, 2 * e - s2 + 1)

    # case 1 + 2
    c12 = c1 | c2
    a_low = np.mod(a + r1, s1 + 1)
    a_high = (s1 - e) + np.mod(e - a + r1, den1_high)
    out_a[c12] = np.where(low1[c12], a_low[c12], a_high[c12])
    out_b[c12] = s1[c12] - out_a[c12]
    c_low = np.mod(c + r2, s2 + 1)
    c_high = e - np.mod(e - c + r2, den2_high)
    out_c[c12] = np.where(low2[c12], c_low[c12], c_high[c12])
    out_d[c12] = s[c12] - out_a[c12] - out_b[c12] - out_c[c12]

    # case 3
    a_low3 = np.mod(a + r1, s1 + 1)
    a_high3 = (s1 - e) + np.mod(e - a + r1, den1_high)
    out_a[c3] = np.where(low1[c3], a_low3[c3], a_high3[c3])
    out_c[c3] = s1[c3] - out_a[c3]
    b_low3 = np.mod(b + r2, s2 + 1)
    b_high3 = e - np.mod(e - b + r2, den2_high)
    out_b[c3] = np.where(low2[c3], b_low3[c3], b_high3[c3])
    out_d[c3] = s[c3] - out_a[c3] - out_b[c3] - out_c[c3]

    # case 4
    b_low4 = np.mod(b + r1, s1 + 1)
    b_high4 = (s1 - e) + np.mod(e - b + r1, den1_high)
    out_b[c4] = np.where(low1[c4], b_low4[c4], b_high4[c4])
    out_c[c4] = s1[c4] - out_b[c4]
    a_low4 = np.mod(a + r2, s2 + 1)
    a_high4 = e - np.mod(e - a + r2, den2_high)
    out_a[c4] = np.where(low2[c4], a_low4[c4], a_high4[c4])
    out_d[c4] = s[c4] - out_a[c4] - out_b[c4] - out_c[c4]

    return np.stack([out_a, out_b, out_c, out_d], axis=1).astype(np.int64, copy=False)


def _decrypt_groups4_branch_reduced(
    groups_enc: np.ndarray,
    block_key: int,
    block_index: int,
    *,
    group_offset: int = 0,
) -> np.ndarray:
    if groups_enc.size == 0:
        return groups_enc.astype(np.int64, copy=True)
    g = groups_enc.astype(np.int64, copy=False)
    a_ = g[:, 0]
    b_ = g[:, 1]
    c_ = g[:, 2]
    d_ = g[:, 3]
    e = 256

    s = a_ + b_ + c_ + d_
    c1 = (s >= 0) & (s < e)
    c2 = (s >= e) & (s <= 2 * e)
    c3 = (s > 2 * e) & (s <= 3 * e)
    c4 = ~(c1 | c2 | c3)

    s1 = np.empty_like(s)
    s1[c1 | c2] = a_[c1 | c2] + b_[c1 | c2]
    s1[c3] = a_[c3] + c_[c3]
    s1[c4] = b_[c4] + c_[c4]
    s2 = s - s1

    m1 = np.maximum(1, np.where(s1 < e, s1 + 1, 2 * e - s1 + 1)).astype(np.int64)
    m2 = np.maximum(1, np.where(s2 < e, s2 + 1, 2 * e - s2 + 1)).astype(np.int64)

    r1 = np.empty_like(s, dtype=np.int64)
    r2 = np.empty_like(s, dtype=np.int64)
    for i in range(s.shape[0]):
        rr1, rr2 = _derive_group_pair_keys(
            int(m1[i]),
            int(m2[i]),
            int(block_key),
            int(block_index),
            int(group_offset + i),
        )
        r1[i] = rr1
        r2[i] = rr2

    out_a = a_.copy()
    out_b = b_.copy()
    out_c = c_.copy()
    out_d = d_.copy()

    low1 = s1 < e
    low2 = s2 < e
    den1_high = np.maximum(1, 2 * e - s1 + 1)
    den2_high = np.maximum(1, 2 * e - s2 + 1)

    # case 1 + 2
    c12 = c1 | c2
    a_low = np.mod(a_ - r1, s1 + 1)
    a_high = e - np.mod(a_ - s1 + e - r1, den1_high)
    out_a[c12] = np.where(low1[c12], a_low[c12], a_high[c12])
    out_b[c12] = s1[c12] - out_a[c12]
    c_low = np.mod(c_ - r2, s2 + 1)
    c_high = e - np.mod(e - c_ - r2, den2_high)
    out_c[c12] = np.where(low2[c12], c_low[c12], c_high[c12])
    out_d[c12] = s[c12] - out_a[c12] - out_b[c12] - out_c[c12]

    # case 3
    a_low3 = np.mod(a_ - r1, s1 + 1)
    a_high3 = e - np.mod(a_ - s1 + e - r1, den1_high)
    out_a[c3] = np.where(low1[c3], a_low3[c3], a_high3[c3])
    out_c[c3] = s1[c3] - out_a[c3]
    b_low3 = np.mod(b_ - r2, s2 + 1)
    b_high3 = e - np.mod(e - b_ - r2, den2_high)
    out_b[c3] = np.where(low2[c3], b_low3[c3], b_high3[c3])
    out_d[c3] = s[c3] - out_a[c3] - out_b[c3] - out_c[c3]

    # case 4
    b_low4 = np.mod(b_ - r1, s1 + 1)
    b_high4 = e - np.mod(b_ - s1 + e - r1, den1_high)
    out_b[c4] = np.where(low1[c4], b_low4[c4], b_high4[c4])
    out_c[c4] = s1[c4] - out_b[c4]
    a_low4 = np.mod(a_ - r2, s2 + 1)
    a_high4 = e - np.mod(e - a_ - r2, den2_high)
    out_a[c4] = np.where(low2[c4], a_low4[c4], a_high4[c4])
    out_d[c4] = s[c4] - out_a[c4] - out_b[c4] - out_c[c4]

    return np.stack([out_a, out_b, out_c, out_d], axis=1).astype(np.int64, copy=False)


# --- Block Processing Wrappers (3-pixel) ---
def spe_encrypt_3px_block(flat_block_uint8, key):
    encrypted_block = np.zeros_like(flat_block_uint8)
    n = len(flat_block_uint8)
    
    # 1. Main loop (divisible by 3)
    limit = n - (n % 3)
    for i in range(0, limit, 3):
        encrypted_block[i : i + 3] = encrypt_block_3pixel(flat_block_uint8[i : i + 3], key)
        
    # 2. Handle leftovers (Overlap Encryption)
    if n % 3 != 0:
        # If leftovers exist, borrow from the end of the encrypted part
        # to form a group of 3.
        # Ex: process [n-3 : n], which overlaps with the last group.
        if n >= 3:
            remainder_group = np.zeros(3, dtype=np.uint8)
            # Fill from previously encrypted part + leftovers
            # Indices: n-3, n-2, n-1
            # Note: The part from n-3 to limit is already encrypted. 
            # The part from limit to n is raw.
            # We take the combined slice and encrypt it.
            
            # Construct the group from the current state of 'encrypted_block' (which has raw leftovers at end)
            # Copy raw leftovers first
            encrypted_block[limit : n] = flat_block_uint8[limit : n]
            
            group_slice = encrypted_block[n-3 : n]
            encrypted_block[n-3 : n] = encrypt_block_3pixel(group_slice, key)
        else:
            # Block is tiny (< 3 pixels), cannot encrypt with 3px SPE.
            encrypted_block[limit : n] = flat_block_uint8[limit : n]
            
    return encrypted_block

def spe_decrypt_3px_block(flat_encrypted_block_uint8, key):
    decrypted_block = flat_encrypted_block_uint8.copy()
    n = len(flat_encrypted_block_uint8)
    limit = n - (n % 3)

    # 1. Decrypt leftovers (Reverse order: Overlap first)
    if n % 3 != 0:
        if n >= 3:
            group_slice = decrypted_block[n-3 : n]
            decrypted_block[n-3 : n] = decrypt_block_3pixel(group_slice, key)
        # If n < 3, it was skipped during encryption, so do nothing.

    # 2. Main loop
    for i in range(0, limit, 3):
        decrypted_block[i : i + 3] = decrypt_block_3pixel(decrypted_block[i : i + 3], key)
            
    return decrypted_block


# --- Block Processing Wrappers (4-pixel) ---
# --------------------------------------------------------------------------
# 4px SPE wrappers (Hybrid Grouping; no overlap)
# --------------------------------------------------------------------------
# Why this exists:
#   In the original paper-style implementation, blocks are assumed to have
#   a pixel count divisible by 4 (e.g., b×b with b even, and images sized so
#   that all blocks are full). Once we support arbitrary image sizes, the
#   boundary blocks (rightmost / bottom) can have pixel counts not divisible
#   by 4. The previous "overlap" strategy re-encrypted already encrypted
#   int16 values, which can produce out-of-range ciphertext values and
#   visible artifacts after uint8 preview clipping (e.g., a bright/white edge).
#
#   This refactor uses a deterministic Hybrid Grouping: cover the 1-D block
#   with 4-pixel groups where possible, and use 3-pixel groups for the tail
#   when n%4 != 0, so that every pixel is encrypted exactly once.
#
#   For tiny blocks with n in {1,2,5} where pure 3/4 grouping is impossible,
#   we use a tiny-tail reversible fallback that is still sum-preserving:
#   - n=1: identity (the only exact-sum mapping on one uint8 value)
#   - n=2: keyed 2px sum-preserving bijection
#   These cases only occur on extremely thin boundary blocks.

def _pair2_domain_from_sum(s: int) -> tuple[int, int]:
    """Return (lo, m) for 2-pixel tuples with fixed sum s and uint8 bounds."""
    si = int(s)
    if si < 0 or si > 510:
        raise ValueError(f"2px sum out of range: {si}")
    if si <= 255:
        return 0, si + 1
    return si - 255, 511 - si


def _encrypt_pair2_sum_preserving(pair_u8: np.ndarray, key: int) -> np.ndarray:
    """2px reversible transform with exact pair-sum preservation."""
    if int(pair_u8.size) != 2:
        raise ValueError("2px sum-preserving encrypt expects exactly 2 values")
    a = int(pair_u8[0])
    b = int(pair_u8[1])
    s = a + b
    lo, m = _pair2_domain_from_sum(s)
    t = a - lo
    if t < 0 or t >= m:
        raise AssertionError("pair index out of valid domain")
    r = (int(key) & 0xFF) % m
    t2 = (t + r) % m
    a2 = lo + t2
    b2 = s - a2
    return np.array([a2, b2], dtype=np.int16)


def _decrypt_pair2_sum_preserving(pair_i16: np.ndarray, key: int) -> np.ndarray:
    """Inverse of _encrypt_pair2_sum_preserving."""
    if int(pair_i16.size) != 2:
        raise ValueError("2px sum-preserving decrypt expects exactly 2 values")
    a2 = int(pair_i16[0])
    b2 = int(pair_i16[1])
    s = a2 + b2
    lo, m = _pair2_domain_from_sum(s)
    t2 = a2 - lo
    if t2 < 0 or t2 >= m:
        raise AssertionError("cipher pair index out of valid domain")
    r = (int(key) & 0xFF) % m
    t = (t2 - r) % m
    a = lo + t
    b = s - a
    return np.array([a, b], dtype=np.uint8)


def _fallback_add_enc_u8_to_i16(flat_u8: np.ndarray, key: int) -> np.ndarray:
    """Tiny-tail fallback (encrypt): reversible and sum-preserving.

    - n=1: identity (the only exact-sum choice over uint8 domain).
    - n=2: 2px sum-preserving reversible map.
    """
    n = int(flat_u8.size)
    if n == 0:
        return np.empty(0, dtype=np.int16)
    if n == 1:
        return flat_u8.astype(np.int16, copy=False)
    if n == 2:
        return _encrypt_pair2_sum_preserving(flat_u8.astype(np.uint8, copy=False), key)
    raise ValueError(f"Unexpected fallback tail length: {n}")


def _fallback_add_dec_i16_to_u8(flat_i16: np.ndarray, key: int) -> np.ndarray:
    """Inverse of _fallback_add_enc_u8_to_i16 (decrypt)."""
    n = int(flat_i16.size)
    if n == 0:
        return np.empty(0, dtype=np.uint8)
    if n == 1:
        return np.clip(flat_i16, 0, 255).astype(np.uint8, copy=False)
    if n == 2:
        return _decrypt_pair2_sum_preserving(flat_i16.astype(np.int16, copy=False), key)
    raise ValueError(f"Unexpected fallback tail length: {n}")


def _hybrid_plan_4px(n: int) -> tuple[int, int, int]:
    """Plan a 4px-mode block of length n as (n4, n3, n_fallback).

    - n4: number of pixels processed by 4px groups (multiple of 4)
    - n3: number of pixels processed by 3px groups (multiple of 3)
    - n_fallback: remaining pixels (only possible for n in {1,2,5})
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return 0, 0, 0

    rem = n % 4
    if rem == 0:
        return n, 0, 0
    if rem == 1:
        # Use 3+3+3 at the tail (9 pixels) when possible: n = 4k + 9
        if n >= 9:
            return n - 9, 9, 0
        # n is 1 or 5
        if n >= 4:
            return 4, 0, n - 4  # 5 -> 4 + 1(fallback)
        return 0, 0, n          # 1 -> fallback
    if rem == 2:
        # Tail as 3+3 (6 pixels): n = 4k + 6
        if n >= 6:
            return n - 6, 6, 0
        return 0, 0, n          # 2 -> fallback
    # rem == 3
    # Tail as 3 pixels: n = 4k + 3 (works for n>=3)
    if n >= 3:
        return n - 3, 3, 0
    return 0, 0, n


def spe_encrypt_4px_block(
    flat_block_uint8: np.ndarray,
    key: int,
    *,
    block_index: int = 0,
    use_branch_reduced: bool = True,
    enable_extreme_perturb: bool = True,
) -> np.ndarray:
    """Apply 4px SPE to an 1-D uint8 block. Returns int16 ciphertext.

    Hybrid Grouping rule (deterministic, metadata-free):
      - If n % 4 == 0: use all 4px groups
      - If n % 4 == 1: use ... + (3,3,3) tail  (i.e., 4k + 9)
      - If n % 4 == 2: use ... + (3,3) tail    (i.e., 4k + 6)
      - If n % 4 == 3: use ... + (3) tail      (i.e., 4k + 3)

    For n in {1,2,5}, we use a tiny reversible fallback transform.
    """
    n = int(flat_block_uint8.size)
    out = np.empty(n, dtype=np.int16)
    if n == 0:
        return out

    n4, n3, nfb = _hybrid_plan_4px(n)

    # 4px groups
    gcount4 = n4 // 4
    if gcount4 > 0:
        groups = flat_block_uint8[:n4].reshape(gcount4, 4).astype(np.int64, copy=False)

        if enable_extreme_perturb:
            perturbed = np.empty_like(groups)
            for gi in range(gcount4):
                perturbed[gi] = _apply_extreme_sum_balanced_perturb(
                    groups[gi],
                    key,
                    block_index,
                    gi,
                )
            groups = perturbed

        if use_branch_reduced:
            enc_groups = _encrypt_groups4_branch_reduced(
                groups,
                key,
                block_index,
                group_offset=0,
            )
        else:
            enc_groups = np.empty_like(groups, dtype=np.int64)
            for gi in range(gcount4):
                case_id, _s, s1, s2 = _case_layout_for_group(*groups[gi], e=256)
                if case_id == 1:
                    m1 = s1 + 1
                    m2 = s2 + 1
                else:
                    m1 = _modulus_from_partial_sum(s1, e=256)
                    m2 = _modulus_from_partial_sum(s2, e=256)
                r_pair = _derive_group_pair_keys(m1, m2, key, block_index, gi)
                enc_groups[gi] = encrypt_block_4pixel(groups[gi], key, r_pair=r_pair)

        out[:n4] = enc_groups.reshape(-1).astype(np.int16, copy=False)

    # 3px tail groups
    tail3_start = n4
    for j in range(tail3_start, tail3_start + n3, 3):
        grp3 = flat_block_uint8[j:j + 3]
        out[j:j + 3] = encrypt_block_3pixel(grp3, key).astype(np.int16)

    # fallback tail (n in {1,2,5})
    if nfb:
        fb_start = n4 + n3
        out[fb_start:] = _fallback_add_enc_u8_to_i16(flat_block_uint8[fb_start:], key)

    return out


def spe_decrypt_4px_block(
    flat_encrypted_block_int16: np.ndarray,
    key: int,
    *,
    block_index: int = 0,
    use_branch_reduced: bool = True,
    enable_extreme_perturb: bool = True,
) -> np.ndarray:
    """Inverse of spe_encrypt_4px_block. Input is int16 ciphertext; output is uint8."""
    n = int(flat_encrypted_block_int16.size)
    out = np.empty(n, dtype=np.uint8)
    if n == 0:
        return out

    n4, n3, nfb = _hybrid_plan_4px(n)

    # 4px groups
    gcount4 = n4 // 4
    if gcount4 > 0:
        groups_enc = flat_encrypted_block_int16[:n4].reshape(gcount4, 4).astype(np.int64, copy=False)

        if use_branch_reduced:
            dec_groups = _decrypt_groups4_branch_reduced(
                groups_enc,
                key,
                block_index,
                group_offset=0,
            )
        else:
            dec_groups = np.empty_like(groups_enc, dtype=np.int64)
            for gi in range(gcount4):
                case_id, _s, s1, s2 = _case_layout_for_group(*groups_enc[gi], e=256)
                if case_id == 1:
                    m1 = s1 + 1
                    m2 = s2 + 1
                else:
                    m1 = _modulus_from_partial_sum(s1, e=256)
                    m2 = _modulus_from_partial_sum(s2, e=256)
                r_pair = _derive_group_pair_keys(m1, m2, key, block_index, gi)
                dec_groups[gi] = decrypt_block_4pixel(groups_enc[gi], key, r_pair=r_pair)

        if enable_extreme_perturb:
            restored = np.empty_like(dec_groups)
            for gi in range(gcount4):
                restored[gi] = _undo_extreme_sum_balanced_perturb(
                    dec_groups[gi],
                    key,
                    block_index,
                    gi,
                )
            dec_groups = restored

        dec_groups = np.clip(dec_groups, 0, 255).astype(np.uint8, copy=False)
        out[:n4] = dec_groups.reshape(-1)

    # 3px tail groups
    tail3_start = n4
    for j in range(tail3_start, tail3_start + n3, 3):
        grp3 = flat_encrypted_block_int16[j:j + 3].astype(np.uint8, copy=False)
        out[j:j + 3] = decrypt_block_3pixel(grp3, key)

    # fallback tail (n in {1,2,5})
    if nfb:
        fb_start = n4 + n3
        out[fb_start:] = _fallback_add_dec_i16_to_u8(flat_encrypted_block_int16[fb_start:], key)

    return out
