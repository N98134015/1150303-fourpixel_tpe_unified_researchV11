"""fourpixel_tpe.spe_core

核心：SPE (3-pixel/4-pixel) 加/解密。

注意：本檔案中的四個核心函式
  - encrypt_block_3pixel
  - decrypt_block_3pixel
  - encrypt_block_4pixel
  - decrypt_block_4pixel
以及其 block wrapper
  - spe_encrypt_3px_block / spe_decrypt_3px_block
  - spe_encrypt_4px_block / spe_decrypt_4px_block
皆直接自 1140918.ipynb 擷取並原樣保留（僅搬移到 .py）。
"""

import numpy as np

def encrypt_block_3pixel(block, key):
    a, b, c = block.astype(np.int32)
    d = 255
    s = a + b + c
    a_p, b_p, c_p = 0, 0, 0  # Initialize
    try:  # Add error handling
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
    except Exception as e:
        print(f"Error during encryption for block {block} with key {key}: {e}")
        a_p, b_p, c_p = a, b, c
    return np.array([max(0, min(255, a_p)), max(0, min(255, b_p)), max(0, min(255, c_p))], dtype=np.uint8)


# --- SPE (3-pixel) 解密 ---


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
                b = b_p  # Fallback

            a = -1
            divisor_a = s - b + 1
            if divisor_a != 0:
                for Ka in range(256):
                    temp_a = (divisor_a) * Ka + a_p - key
                    if 0 <= temp_a <= 255:
                        a = temp_a
                        break
            if a == -1:
                a = a_p  # Fallback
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
                        break  # Fallback
                else:
                    if divisor_b2 != 0:
                        temp_b = key + b_p - divisor_b2 * K
                    else:
                        temp_b = b_p
                        break  # Fallback
                if 0 <= temp_b <= 255:
                    b = temp_b
                    break
            if b == -1:
                b = b_p  # Fallback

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
                        break  # Fallback
                else:
                    if divisor_a2 != 0:
                        temp_a = (key - a_p + term_sb) - divisor_a2 * K
                    else:
                        temp_a = a_p
                        break  # Fallback
                if 0 <= temp_a <= 255:
                    a = temp_a
                    break
            if a == -1:
                a = a_p  # Fallback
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
                    break  # Fallback
                if 0 <= temp_c <= 255:
                    c = temp_c
                    break
            if c == -1:
                c = c_p  # Fallback

            a = -1
            term_sc = s - c
            divisor_a3 = 2 * d - term_sc + 1
            for K in range(256):
                temp_a = -1
                if divisor_a3 != 0:
                    temp_a = (key - a_p + term_sc) - divisor_a3 * K
                else:
                    temp_a = a_p
                    break  # Fallback
                if 0 <= temp_a <= 255:
                    a = temp_a
                    break
            if a == -1:
                a = a_p  # Fallback
            b = s - a - c
        else:
            a, b, c = a_p, b_p, c_p
    except Exception as e:
        print(f"Error during decryption for block_enc {block_enc} with key {key}: {e}")
        a, b, c = a_p, b_p, c_p
    return np.array([max(0, min(255, a)), max(0, min(255, b)), max(0, min(255, c))], dtype=np.uint8)

# --- ★ MODIFIED Core SPE Encryption (Returns int64/int16) ★ ---
# (Renamed back to original name, keeps new logic)


def encrypt_block_4pixel(block, key):
    """
    Encrypts a uint8 block using 4-pixel SPE, returns raw int64 result
    to avoid clamping loss.
    """
    if not isinstance(block, np.ndarray):
        block = np.array(block)
    if block.size != 4:
        print(f"Warning: encrypt_block_4pixel size {block.size} != 4. Returning as int64.")
        return block.astype(np.int64)  # Return input cast to expected type on error

    if not np.all((block >= 0) & (block <= 255)):
        print(f"Warning: encrypt_block_4pixel input {block} out of range. Clamping input.")
        block = np.clip(block, 0, 255)

    a, b, c, d_val = block.astype(np.int64)
    r = int(key)
    e = 256
    a_, b_, c_, d_ = a, b, c, d_val

    try:
        s = a + b + c + d_val
        # --- Core SPE Encryption Logic ---
        if 0 <= s < e:
            s1 = a + b
            divisor1 = s1 + 1
            if divisor1 == 0:  # Added check
                raise ValueError("Divisor1 is zero")
            a_ = (a + r) % divisor1
            b_ = s1 - a_
            s2 = s - s1
            divisor2 = s2 + 1
            if divisor2 == 0:  # Added check
                raise ValueError("Divisor2 is zero")
            c_ = (c + r) % divisor2
            d_ = s - a_ - b_ - c_
        elif e <= s <= 2 * e:
            s1 = a + b
            if s1 < e:
                a_ = (a + r) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                if divisor1b == 0:  # Added check
                    raise ValueError("Divisor1b is zero")
                a_ = (s1 - e) + ((e - a + r) % divisor1b)
            b_ = s1 - a_
            s2 = s - s1
            if s2 < e:
                c_ = (c + r) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                if divisor2b == 0:  # Added check
                    raise ValueError("Divisor2b is zero")
                c_ = e - ((e - c + r) % divisor2b)
            d_ = s - a_ - b_ - c_
        elif 2 * e < s <= 3 * e:
            s1 = a + c  # Use a+c
            if s1 < e:
                a_ = (a + r) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                if divisor1b == 0:  # Added check
                    raise ValueError("Divisor1b is zero")
                a_ = (s1 - e) + ((e - a + r) % divisor1b)
            c_ = s1 - a_
            s2 = s - s1  # Use b+d
            if s2 < e:
                b_ = (b + r) % (s2 + 1)  # Encrypt b
            else:
                divisor2b = 2 * e - s2 + 1
                if divisor2b == 0:  # Added check
                    raise ValueError("Divisor2b is zero")
                b_ = e - ((e - b + r) % divisor2b)  # Encrypt b
            d_ = s - a_ - b_ - c_
        else:  # s > 3 * e
            s1 = b + c  # Use b+c
            if s1 < e:
                b_ = (b + r) % (s1 + 1)  # Encrypt b
            else:
                divisor1b = 2 * e - s1 + 1
                if divisor1b == 0:  # Added check
                    raise ValueError("Divisor1b is zero")
                b_ = (s1 - e) + ((e - b + r) % divisor1b)  # Encrypt b
            c_ = s1 - b_
            s2 = s - s1  # Use a+d
            if s2 < e:
                a_ = (a + r) % (s2 + 1)  # Encrypt a
            else:
                divisor2b = 2 * e - s2 + 1
                if divisor2b == 0:  # Added check
                    raise ValueError("Divisor2b is zero")
                a_ = e - ((e - a + r) % divisor2b)  # Encrypt a
            d_ = s - a_ - b_ - c_
    except Exception as err:
        print(f"Error during 4-pixel int encryption for block {block} key {r}: {err}")
        # Fallback to initial values (originals)
        pass

    res = np.array([a_, b_, c_, d_], dtype=np.int64)
    return res


# --- ★ MODIFIED Core SPE Decryption (Accepts int64/int16, Returns uint8) ★ ---
# (Renamed back to original name, keeps new logic)


def decrypt_block_4pixel(block_enc_int, key):
    """
    Decrypts an int64/int16 block using 4-pixel SPE, returns uint8 result.
    Assumes block_enc_int contains the raw (unclamped) encrypted values.
    """
    if not isinstance(block_enc_int, np.ndarray):
        block_enc_int = np.array(block_enc_int)
    if block_enc_int.size != 4:
        print(f"Warning: decrypt_block_4pixel size {block_enc_int.size} != 4. Returning as uint8.")
        # Attempt reasonable cast on error, maybe clip?
        return np.clip(block_enc_int, 0, 255).astype(np.uint8)

    # Input is expected to be int64 or int16 - ensure it's int64 for calculations
    a_, b_, c_, d_ = block_enc_int.astype(np.int64)
    r = int(key)
    e = 256
    a, b, c, d = a_, b_, c_, d_  # Initialize output

    try:
        s = a_ + b_ + c_ + d_  # Sum from potentially out-of-range values
        # --- Core SPE Decryption Logic ---
        if 0 <= s < e:
            s1 = a_ + b_
            divisor1 = s1 + 1
            a = (a_ - r % divisor1 + divisor1) % divisor1
            b = s1 - a
            s2 = s - s1
            divisor2 = s2 + 1
            c = (c_ - r % divisor2 + divisor2) % divisor2
            d = s - a - b - c
        elif e <= s <= 2 * e:
            s1 = a_ + b_
            if s1 < e:
                a = (a_ - r % (s1 + 1) + (s1 + 1)) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                temp_mod_arg = a_ - s1 + e - r
                a = e - ((temp_mod_arg % divisor1b + divisor1b) % divisor1b)
            b = s1 - a
            s2 = s - s1
            if s2 < e:
                c = (c_ - r % (s2 + 1) + (s2 + 1)) % (s2 + 1)
            else:
                divisor2b = 2 * e - s2 + 1
                temp_mod_arg = e - c_ - r
                c = e - ((temp_mod_arg % divisor2b + divisor2b) % divisor2b)
            d = s - a - b - c
        elif 2 * e < s <= 3 * e:
            s1 = a_ + c_  # Use a_+c_
            if s1 < e:
                a = (a_ - r % (s1 + 1) + (s1 + 1)) % (s1 + 1)
            else:
                divisor1b = 2 * e - s1 + 1
                temp_mod_arg = a_ - s1 + e - r
                a = e - ((temp_mod_arg % divisor1b + divisor1b) % divisor1b)
            c = s1 - a
            s2 = s - s1  # Use b_+d_
            if s2 < e:
                b = (b_ - r % (s2 + 1) + (s2 + 1)) % (s2 + 1)  # Decrypt b
            else:
                divisor2b = 2 * e - s2 + 1
                temp_mod_arg = e - b_ - r
                b = e - ((temp_mod_arg % divisor2b + divisor2b) % divisor2b)  # Decrypt b
            d = s - a - b - c
        else:  # s > 3 * e
            s1 = b_ + c_  # Use b_+c_
            if s1 < e:
                b = (b_ - r % (s1 + 1) + (s1 + 1)) % (s1 + 1)  # Decrypt b
            else:
                divisor1b = 2 * e - s1 + 1
                temp_mod_arg = b_ - s1 + e - r
                b = e - ((temp_mod_arg % divisor1b + divisor1b) % divisor1b)  # Decrypt b
            c = s1 - b
            s2 = s - s1  # Use a_+d_
            if s2 < e:
                a = (a_ - r % (s2 + 1) + (s2 + 1)) % (s2 + 1)  # Decrypt a
            else:
                divisor2b = 2 * e - s2 + 1
                temp_mod_arg = e - a_ - r
                a = e - ((temp_mod_arg % divisor2b + divisor2b) % divisor2b)  # Decrypt a
            d = s - a - b - c
    except Exception as err:
        print(f"Error during 4-pixel int decryption for block {block_enc_int} key {r}: {err}")
        # Fallback to initial values (encrypted input) cast to uint8 after clip
        a, b, c, d = np.clip(block_enc_int, 0, 255)  # Clip before return if error
        pass  # Continue to final clipping/casting

    res = np.array([a, b, c, d], dtype=np.int64)
    # Final clip and cast back to uint8, as the original should be in this range
    decrypted_block = np.clip(res, 0, 255).astype(np.uint8)
    return decrypted_block

# --- Block Processing Wrappers (3-pixel, uint8) ---
def spe_encrypt_3px_block(flat_block_uint8, key):
    # Expects uint8, returns uint8
    encrypted_block = np.zeros_like(flat_block_uint8)
    n = len(flat_block_uint8)
    for i in range(0, n, 3):
        p_group = flat_block_uint8[i : min(i + 3, n)]
        if len(p_group) == 3:
            # Call core 3px function
            encrypted_block[i : i + 3] = encrypt_block_3pixel(p_group, key)
        elif len(p_group) > 0:
            encrypted_block[i : i + len(p_group)] = p_group  # Keep leftovers
    return encrypted_block

def spe_decrypt_3px_block(flat_encrypted_block_uint8, key):
    # Expects uint8, returns uint8
    decrypted_block = np.zeros_like(flat_encrypted_block_uint8)
    n = len(flat_encrypted_block_uint8)
    for i in range(0, n, 3):
        c_group = flat_encrypted_block_uint8[i : min(i + 3, n)]
        if len(c_group) == 3:
            # Call core 3px function
            decrypted_block[i : i + 3] = decrypt_block_3pixel(c_group, key)
        elif len(c_group) > 0:
            decrypted_block[i : i + len(c_group)] = c_group  # Keep leftovers
    return decrypted_block

# --- Block Processing Wrappers (4-pixel, uint8 -> int16 / int16 -> uint8) ---
def spe_encrypt_4px_block(flat_block_uint8, key):
    # Expects uint8, returns int16
    n = len(flat_block_uint8)
    encrypted_block_int16 = np.zeros(n, dtype=np.int16)  # Output is int16
    for i in range(0, n, 4):
        p_group_uint8 = flat_block_uint8[i: min(i + 4, n)]
        if len(p_group_uint8) == 4:
            # Call core function returning int64
            encrypted_group_int64 = encrypt_block_4pixel(p_group_uint8, key)
            # Store as int16 (potential clipping/overflow if values > 32767 or < -32768)
            # Check range before casting if necessary, though SPE results likely fit
            encrypted_block_int16[i : i + 4] = encrypted_group_int64.astype(np.int16)
        elif len(p_group_uint8) > 0:
            # Copy leftovers, cast to int16
            encrypted_block_int16[i : i + len(p_group_uint8)] = p_group_uint8.astype(np.int16)
    return encrypted_block_int16

def spe_decrypt_4px_block(flat_encrypted_block_int16, key):
    # Expects int16, returns uint8
    n = len(flat_encrypted_block_int16)
    decrypted_block_uint8 = np.zeros(n, dtype=np.uint8)  # Output is uint8
    for i in range(0, n, 4):
        c_group_int16 = flat_encrypted_block_int16[i : min(i + 4, n)]
        if len(c_group_int16) == 4:
            # Call core function accepting int, returning uint8
            decrypted_group_uint8 = decrypt_block_4pixel(c_group_int16, key)
            decrypted_block_uint8[i : i + 4] = decrypted_group_uint8
        elif len(c_group_int16) > 0:
            # Copy leftovers, clip and cast back to uint8 safely
            decrypted_block_uint8[i : i + len(c_group_int16)] = np.clip(c_group_int16, 0, 255).astype(np.uint8)
    return decrypted_block_uint8