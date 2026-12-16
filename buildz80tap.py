#!/usr/bin/env python3
"""
Build Z80 Autoregressive Character Generation for ZX Spectrum 48

This generates Z80 machine code for ZX Spectrum 48:
1. Tokenize query into 128 buckets (trigram hashing; --query-buckets for more)
2. Initialize context (next 128 buckets) to zero
3. Loop:
   a. Run neural network inference (256 inputs → 64 character outputs)
   b. Argmax to find best character
   c. If EOS (index 63), stop
   d. Print the character via ZX Spectrum ROM
   e. Update context encoding with new character
   f. Repeat until EOS or max length
"""

import numpy as np
from libz80 import Z80Builder
from loadmodel import load_model_params

# ZX Spectrum Constants
ZX_PRINT_A = 0x0010  # RST 10h - print character in A
ZX_CLS = 0x0DAF      # CLS routine
ZX_CHAN_OPEN = 0x1601 # Open channel
ZX_INPUT_LINE = 0x0F2C # Input line routine
MAX_OUTPUT_LEN = 50   # Maximum characters to generate

# Memory layout for ZX Spectrum 48K
# Code + weights are ~40 KB, so they cannot start at 32768 (0x8000): that
# would run past 0xFFFF. 24576 (0x6000) leaves room below for BASIC and the
# stack (CLEAR 24575) and still fits under the UDGs at 0xFF58.
ORG_ADDR = 0x6000


def pack_fast_weights(weights: np.ndarray) -> bytes:
    """Pack 2-bit weights for the fast layer loop: 4 per byte, first weight in
    the top bits. Codes are chosen so two ADD A,A decode them through carry:
    00 = 0, 01 = +1, 11 = -1, 10 = -2."""
    code = {0: 0, 1: 1, -1: 3, -2: 2}
    w = np.clip(np.rint(weights), -2, 1).astype(int)
    assert w.shape[-1] % 4 == 0
    out = bytearray()
    for row in w.reshape(-1, w.shape[-1]):
        for i in range(0, len(row), 4):
            out.append((code[row[i]] << 6) | (code[row[i + 1]] << 4)
                       | (code[row[i + 2]] << 2) | code[row[i + 3]])
    return bytes(out)


def pack_2bit_weights(weights: np.ndarray) -> bytes:
    """Pack 2-bit weights: 4 per byte, LSB first"""
    flat = weights.flatten()
    mapped = np.clip(flat + 2, 0, 3).astype(np.uint8)

    packed = []
    for i in range(0, len(mapped), 4):
        chunk = mapped[i:i+4]
        if len(chunk) < 4:
            chunk = np.pad(chunk, (0, 4 - len(chunk)), constant_values=2)
        byte = int(chunk[0]) | (int(chunk[1]) << 2) | (int(chunk[2]) << 4) | (int(chunk[3]) << 6)
        packed.append(byte)

    return bytes(packed)


def build_tap_header(filename: str, start: int, length: int) -> bytes:
    """Build ZX Spectrum TAP header block"""
    # TAP format: [length_lo, length_hi, flag, ...data..., checksum]
    # Header is 19 bytes (including flag byte)
    header = bytearray()

    # File type: 3 = CODE
    header.append(3)

    # Filename (10 bytes, padded with spaces)
    fname = filename[:10].ljust(10).encode('ascii')
    header.extend(fname)

    # Data length (2 bytes, little-endian)
    header.append(length & 0xFF)
    header.append((length >> 8) & 0xFF)

    # Start address (2 bytes, little-endian)
    header.append(start & 0xFF)
    header.append((start >> 8) & 0xFF)

    # Unused (2 bytes)
    header.append(0)
    header.append(0)

    # Calculate checksum
    checksum = 0
    for b in header:
        checksum ^= b

    # Build TAP block: length (2 bytes) + flag (0x00 for header) + data + checksum
    tap_block = bytearray()
    tap_block.append(19 & 0xFF)  # Length lo
    tap_block.append(0)           # Length hi
    tap_block.append(0x00)        # Flag: header block
    tap_block.extend(header)
    tap_block.append(checksum)

    return bytes(tap_block)


def build_tap_data(data: bytes) -> bytes:
    """Build ZX Spectrum TAP data block"""
    # Calculate checksum
    checksum = 0xFF  # Data block flag
    for b in data:
        checksum ^= b

    # Build TAP block
    tap_block = bytearray()
    length = len(data) + 2  # +2 for flag and checksum
    tap_block.append(length & 0xFF)
    tap_block.append((length >> 8) & 0xFF)
    tap_block.append(0xFF)  # Flag: data block
    tap_block.extend(data)
    tap_block.append(checksum)

    return bytes(tap_block)


def _basic_number(n: int) -> bytes:
    """BASIC number literal: digits + 0x0E + 5-byte small-integer form"""
    return str(n).encode() + bytes([0x0E, 0, 0, n & 0xFF, n >> 8, 0])


def build_tap_loader(org: int) -> bytes:
    """BASIC autostart loader: 10 CLEAR org-1: LOAD "" CODE: RANDOMIZE USR org"""
    line = (bytes([0xFD]) + _basic_number(org - 1) + b":" +       # CLEAR
            bytes([0xEF]) + b'""' + bytes([0xAF]) + b":" +           # LOAD "" CODE
            bytes([0xF9, 0xC0]) + _basic_number(org) + b"\r")       # RANDOMIZE USR
    prog = bytes([0, 10]) + len(line).to_bytes(2, 'little') + line
    header = bytes([0]) + b"z80ai     " + len(prog).to_bytes(2, 'little') \
        + (10).to_bytes(2, 'little') + len(prog).to_bytes(2, 'little')
    out = bytearray()
    for flag, body in ((0x00, header), (0xFF, prog)):
        chk = flag
        for x in body:
            chk ^= x
        out += (len(body) + 2).to_bytes(2, 'little') + bytes([flag]) + body + bytes([chk])
    return bytes(out)


def build_autoreg(model_path: str = 'command_model_autoreg.pt', answers: list[str] | None = None,
                  abstain: str | None = None, margin: int = 0, nq: int = 128):
    """Build the autoregressive inference for ZX Spectrum"""

    # Load model (supports both .pt and .npz formats)
    print(f"Loading model from {model_path}...")
    params, arch, charset = load_model_params(model_path)

    eos_idx = len(charset) - 1
    num_chars = len(charset)
    print(f"Charset ({num_chars} chars): {repr(charset[:-1])} + EOS")

    # Discover layers
    layer_names = sorted(set(k.replace('_weight', '').replace('_bias', '')
                            for k in params.keys()))
    num_layers = len(layer_names)

    # Get layer dimensions
    layer_sizes = []
    for i, name in enumerate(layer_names):
        w = params[f'{name}_weight']
        if i == 0:
            layer_sizes.append(w.shape[1])
        layer_sizes.append(w.shape[0])

    input_size = layer_sizes[0]  # nq query buckets + 128 context
    assert nq & (nq - 1) == 0 and 128 <= nq <= 2048, f'--query-buckets must be a power of two from 128 to 2048, got {nq}'
    assert input_size == nq + 128, f'model input is {input_size}, expected {nq} query buckets + 128 context'
    output_size = layer_sizes[-1]  # 64 characters

    print(f"Architecture: {' → '.join(map(str, layer_sizes))}")
    print(f"Input: {input_size} (128 query + 128 context)")
    print(f"Output: {output_size} characters")

    # Pack weights and biases
    packed_weights = []
    biases = []
    for name in layer_names:
        packed_weights.append(pack_fast_weights(params[f'{name}_weight']))
        biases.append(params[f'{name}_bias'])

    b = Z80Builder(org=ORG_ADDR)

    # === MAIN ===
    b.label('START')
    # Initialize ZX Spectrum screen
    b.di()  # Disable interrupts during setup

    # Clear screen using ROM routine
    b.ld_a_n(2)  # Channel 2 (upper screen)
    b.call_addr(ZX_CHAN_OPEN)
    b.call_addr(ZX_CLS)

    b.ei()  # Re-enable interrupts

    # Enter chat mode
    b.jp('CHAT')

    # === CHAT MODE: Interactive loop with '>' prompt ===
    b.label('CHAT')
    b.label('CHAT_LOOP')
    # Print newline
    b.ld_a_n(13)
    b.rst(ZX_PRINT_A)

    # Print prompt
    b.ld_a_n(ord('>'))
    b.rst(ZX_PRINT_A)
    b.ld_a_n(ord(' '))
    b.rst(ZX_PRINT_A)

    # Read input into buffer
    b.call('READ_INPUT')

    # Check if empty input
    b.ld_a_mem_label('INPLEN')
    b.or_a()
    b.jr_z('CHAT_LOOP')  # Empty input, prompt again

    # Check for exit command (!)
    b.ld_a_mem_label('INPBUF')
    b.cp_n(ord('!'))
    b.jp_z('CHAT_EXIT')

    # Process and generate response
    b.call('TOKENIZE')
    b.call('CLEAR_CTX')
    b.call('GENERATE')

    # Loop for next input
    b.jp('CHAT_LOOP')

    b.label('CHAT_EXIT')
    # Return to BASIC
    b.ld_a_n(13)
    b.rst(ZX_PRINT_A)
    b.ret()

    # === READ_INPUT: Read a line of input from ZX Spectrum keyboard ===
    b.label('READ_INPUT')
    b.ld_hl_label('INPBUF')
    b.ld_b_n(62)  # Max input length
    b.xor_a()
    b.ld_mem_label_a('INPLEN')

    b.label('RI_LOOP')
    # KEY-INPUT does not wait: with no new key it returns at once with A
    # unchanged, so clear A first and let the checks below loop again.
    b.xor_a()
    b.call_addr(0x10A8)  # KEY_INPUT - returns key in A, or A unchanged

    # Check for ENTER (code 13)
    b.cp_n(13)
    b.jr_z('RI_DONE')

    # Check for DELETE/BACKSPACE (code 12 on ZX Spectrum)
    b.cp_n(12)
    b.jr_z('RI_DELETE')

    # Check if printable (>= 32)
    b.cp_n(32)
    b.jr_c('RI_LOOP')

    # Check if buffer full
    # Keep the key in C: POP AF would restore the flags of the previous
    # compare, and B (max length) does not survive the ROM calls.
    b.ld_c_a()
    b.ld_a_mem_label('INPLEN')
    b.cp_n(62)
    b.ld_a_c()
    b.jr_nc('RI_LOOP')  # Buffer full, ignore

    # Store character
    b.push_af()
    b.push_hl()
    b.ld_hl_label('INPBUF')
    b.ld_c_a()
    b.ld_a_mem_label('INPLEN')
    b.ld_e_a()
    b.ld_d_n(0)
    b.add_hl_de()
    b.ld_a_c()
    b.ld_hl_a()

    # Increment length
    b.ld_a_mem_label('INPLEN')
    b.inc_a()
    b.ld_mem_label_a('INPLEN')

    # Echo character
    b.pop_hl()
    b.pop_af()
    b.rst(ZX_PRINT_A)
    b.jr('RI_LOOP')

    b.label('RI_DELETE')
    # Check if buffer empty
    b.ld_a_mem_label('INPLEN')
    b.or_a()
    b.jr_z('RI_LOOP')

    # Decrement length
    b.dec_a()
    b.ld_mem_label_a('INPLEN')

    # Echo backspace (move cursor left)
    b.ld_a_n(8)
    b.rst(ZX_PRINT_A)
    b.ld_a_n(32)  # Print space
    b.rst(ZX_PRINT_A)
    b.ld_a_n(8)  # Move back again
    b.rst(ZX_PRINT_A)
    b.jr('RI_LOOP')

    b.label('RI_DONE')
    b.ld_a_n(13)
    b.rst(ZX_PRINT_A)
    b.ret()

    # === GENERATE: Main generation loop ===
    b.label('GENERATE')
    b.di()
    b.call('QPRE')
    b.ld_iy_nn(0x5C3A)
    b.ei()
    b.ld_a_n(MAX_OUTPUT_LEN)
    b.ld_mem_label_a('GENCNT')

    if answers:
        b.call('ANS_RESET')
    if abstain:
        b.ld_a_n(1); b.ld_mem_label_a('FIRSTD')

    b.label('GENLOOP')
    if answers:
        # Constrained decoding: only characters that continue one of the
        # allowed answers can win. With a single candidate left there is
        # nothing to decide, so skip the network for this step.
        b.call('ANS_CANDS')
        b.ld_a_mem_label('NALLOW')
        b.cp_n(1)
        b.jr_nz('GEN_INFER')
        b.ld_a_mem_label('LASTC')
        b.ld_mem_label_a('RESULT')
        b.jp('GEN_CHOSEN')
        b.label('GEN_INFER')
    # The layers use IY as a pointer, but the 48K ROM interrupt handler
    # writes through IY (FRAMES, keyboard): no interrupts while it is in use.
    b.di()
    # Run inference through all layers
    for i in range(num_layers):
        b.call(f'LAYER{i+1}')
        if i < num_layers - 1:
            b.call(f'RELU{i+1}')

    # Find best character
    b.call('ARGMAX_ALLOWED' if answers else 'ARGMAX')
    b.ld_iy_nn(0x5C3A)  # The ROM print routine needs IY = ERR_NR
    b.ei()
    if abstain:
        # On the first decision only: if the winner beats the runner-up by
        # less than the margin, the network is unsure. Say so and stop.
        b.ld_a_mem_label('FIRSTD'); b.or_a(); b.jr_z('GEN_SURE')
        b.xor_a(); b.ld_mem_label_a('FIRSTD')
        b.call('MARGIN')
        b.ld_de_nn(margin); b.or_a(); b.sbc_hl_de()
        b.jr_nc('GEN_SURE')
        b.ld_hl_label('ABSTXT')
        b.label('ABS_LP')
        b.ld_a_hl(); b.or_a(); b.ret_z()
        b.push_hl(); b.rst(ZX_PRINT_A); b.pop_hl()
        b.inc_hl(); b.jr('ABS_LP')
        b.label('GEN_SURE')
    if answers:
        b.label('GEN_CHOSEN')
        b.call('ANS_PRUNE')

    # Check for EOS
    b.ld_a_mem_label('RESULT')
    b.cp_n(eos_idx)
    b.ret_z()  # Return if EOS

    # Print character
    b.call('PRINTCH')

    # Update context with new character
    b.call('UPDATE_CTX')

    # Loop if not done
    b.ld_a_mem_label('GENCNT')
    b.dec_a()
    b.ld_mem_label_a('GENCNT')
    b.jr_nz('GENLOOP')
    b.ret()

    # === PRINTCH: Print character from RESULT ===
    b.label('PRINTCH')
    b.ld_a_mem_label('RESULT')
    # Look up in character table
    b.ld_hl_label('CHARTBL')
    b.ld_c_a()
    b.ld_b_n(0)
    b.add_hl_bc()
    b.ld_a_hl()
    b.rst(ZX_PRINT_A)  # Use ZX Spectrum ROM print
    b.ret()

    # === UPDATE_CTX: Update context encoding with new character ===
    b.label('UPDATE_CTX')
    # Shift context characters left
    b.ld_hl_label('CTXCHARS')
    b.inc_hl()  # Point to char 1
    b.ld_de_label('CTXCHARS')  # Point to char 0
    b.ld_bc_nn(7)  # Copy 7 bytes
    b.ldir()

    # Store new character at end
    b.ld_a_mem_label('RESULT')
    b.ld_hl_label('CHARTBL')
    b.ld_c_a()
    b.ld_b_n(0)
    b.add_hl_bc()
    b.ld_a_hl()
    # Convert to lowercase for hashing
    b.cp_n(ord('A'))
    b.jr_c('UPD_STORE')
    b.cp_n(ord('Z') + 1)
    b.jr_nc('UPD_STORE')
    b.add_a_n(0x20)
    b.label('UPD_STORE')
    b.ld_hl_label('CTXCHARS')
    b.ld_de_nn(7)
    b.add_hl_de()
    b.ld_hl_a()

    # Re-encode context into buckets
    b.call('ENCODE_CTX')
    b.ret()

    # === ENCODE_CTX: Encode CTXCHARS into context buckets ===
    b.label('ENCODE_CTX')
    # Clear context buckets (last 128 of TOKBUF)
    b.ld_hl_label('TOKBUF')
    b.ld_de_nn(nq * 2)  # query buckets * 2 bytes
    b.add_hl_de()
    b.ld_d_h()
    b.ld_e_l()
    b.inc_de()
    b.xor_a()
    b.ld_hl_a()
    b.ld_bc_nn(255)  # 128*2 - 1
    b.ldir()

    # Hash n-grams (1,2,3-grams with position)
    b.ld_a_n(0)
    b.ld_mem_label_a('CTXPOS')

    # For each n-gram length
    b.ld_a_n(1)
    b.ld_mem_label_a('CTXN')

    b.label('CTX_NLOOP')
    # For each position
    b.xor_a()
    b.ld_mem_label_a('CTXPOS')

    b.label('CTX_PLOOP')
    # Check if we have enough chars for this n-gram
    b.ld_a_n(9)  # 8 + 1
    b.ld_hl_label('CTXN')
    b.sub_hl_ind()  # A = 9 - (CTXN) = max_pos
    b.ld_b_a()
    b.ld_a_mem_label('CTXPOS')
    b.cp_b()
    b.jr_nc('CTX_NEXT_N')

    # Hash this n-gram
    b.call('CTX_HASH')

    # Next position
    b.ld_a_mem_label('CTXPOS')
    b.inc_a()
    b.ld_mem_label_a('CTXPOS')
    b.jr('CTX_PLOOP')

    b.label('CTX_NEXT_N')
    b.ld_a_mem_label('CTXN')
    b.inc_a()
    b.ld_mem_label_a('CTXN')
    b.cp_n(4)  # n = 1,2,3
    b.jr_c('CTX_NLOOP')
    b.ret()

    # === CTX_HASH: Hash n-gram at position CTXPOS with length CTXN ===
    b.label('CTX_HASH')
    # hash = pos * 7
    b.ld_a_mem_label('CTXPOS')
    b.ld_l_a()
    b.ld_h_n(0)
    b.add_hl_hl()  # *2
    b.add_hl_hl()  # *4
    b.add_hl_hl()  # *8
    b.ld_d_h()
    b.ld_e_l()
    b.ld_a_mem_label('CTXPOS')
    b.ld_l_a()
    b.ld_h_n(0)
    b.ex_de_hl()
    b.or_a()
    b.sbc_hl_de()  # *7
    b.push_hl()  # Save hash

    # Get pointer to chars
    b.ld_hl_label('CTXCHARS')
    b.ld_a_mem_label('CTXPOS')
    b.ld_c_a()
    b.ld_b_n(0)
    b.add_hl_bc()
    b.ex_de_hl()  # DE = char pointer

    b.pop_hl()  # Restore hash

    # For each char in n-gram
    b.ld_a_mem_label('CTXN')
    b.ld_b_a()

    b.label('CTX_HLOOP')
    b.push_bc()
    # hash = hash * 31 + char
    b.push_hl()
    b.add_hl_hl()  # *2
    b.add_hl_hl()  # *4
    b.add_hl_hl()  # *8
    b.add_hl_hl()  # *16
    b.add_hl_hl()  # *32
    b.pop_bc()
    b.or_a()
    b.sbc_hl_bc()  # *31
    b.ld_a_de()
    b.ld_c_a()
    b.ld_b_n(0)
    b.add_hl_bc()  # + char
    b.inc_de()
    b.pop_bc()
    b.djnz('CTX_HLOOP')

    # bucket = (hash & 127) + 128
    b.ld_a_l()
    b.and_n(127)

    # Add to bucket (context is at TOKBUF + 256)
    b.ld_l_a()
    b.ld_h_n(0)
    b.add_hl_hl()  # *2 for word offset
    b.ld_de_label('TOKBUF')
    b.push_hl()
    b.ld_hl_nn(nq * 2)
    b.add_hl_de()
    b.ex_de_hl()
    b.pop_hl()
    b.add_hl_de()

    # Increment bucket value by 32
    b.ld_e_hl()
    b.inc_hl()
    b.ld_d_hl()
    b.push_hl()
    b.ld_hl_nn(32)
    b.add_hl_de()
    b.ex_de_hl()
    b.pop_hl()
    b.ld_hl_d()
    b.dec_hl()
    b.ld_hl_e()
    b.ret()

    # === CLEAR_CTX: Initialize context with spaces ===
    b.label('CLEAR_CTX')
    # Set CTXCHARS to 8 spaces
    b.ld_hl_label('CTXCHARS')
    b.ld_a_n(ord(' '))
    for _ in range(8):
        b.ld_hl_a()
        b.inc_hl()

    # Encode the initial spaces into context buckets
    b.jp('ENCODE_CTX')  # This will return for us

    # === Layers ===
    # Layer 1 sees 128 query buckets + 128 context buckets. The query half
    # does not change while answering, so QPRE computes bias + Wq.query once
    # per question into QB, and LAYER1 only runs the context half.

    def dot_call(label, w, inp, nbytes, rows, init, out, shift):
        b.label(label)
        b.ld_hl_label(w); b.ld_mem_label_hl('D_W')
        b.ld_hl_label(inp); b.ld_mem_label_hl('D_IN')
        b.ld_hl_label(init); b.ld_mem_label_hl('D_INIT')
        b.ld_hl_label(out); b.ld_mem_label_hl('D_OUT')
        b.ld_a_n(nbytes); b.ld_mem_label_a('D_NB')
        b.ld_a_n(rows & 0xFF); b.ld_mem_label_a('D_ROWS')
        b.ld_a_n(1 if shift else 0); b.ld_mem_label_a('D_SHIFT')
        b.jp('DOT')

    dot_call('QPRE', 'WQ1', 'TOKBUF', nq // 4, layer_sizes[1], 'BIAS1', 'QB', False)
    for i in range(num_layers):
        in_size, out_size = layer_sizes[i], layer_sizes[i + 1]
        out_buf = 'OUTBUF' if i == num_layers - 1 else ('BUF_A' if (i + 1) % 2 == 1 else 'BUF_B')
        if i == 0:
            dot_call('LAYER1', 'WC1', 'TOKCTX', 128 // 4, out_size, 'QB', out_buf, True)
        else:
            in_buf = 'BUF_A' if (i % 2 == 1) else 'BUF_B'
            dot_call(f'LAYER{i+1}', f'WTS{i+1}', in_buf, in_size // 4, out_size,
                     f'BIAS{i+1}', out_buf, True)

    # === DOT: out[r] = (init[r] + sum w[r][c] * in[c]) >> (2 if shift) ===
    # BC = weights, IX = inputs, HL = accumulator, DE = input value,
    # A = weight bits, A' = bytes left in the row. Needs interrupts off.
    b.label('DOT')
    b.ld_bc_mem_label('D_W')
    b.label('DROW')
    b.ld_hl_mem_label('D_INIT')
    b.ld_e_hl(); b.inc_hl(); b.ld_d_hl(); b.inc_hl()
    b.ld_mem_label_hl('D_INIT')
    b.ld_hl_mem_label('D_IN')
    b.push_hl(); b.pop_ix()
    b.ex_de_hl()
    b.ld_a_mem_label('D_NB')
    b.ex_af_af()
    b.label('DBYTE')
    b.ld_a_bc(); b.inc_bc()
    for k in range(4):
        o = 2 * k
        b.add_a_a(); b.jr_c(f'DN{k}')
        b.add_a_a(); b.jr_nc(f'DE{k}')            # 00: zero, skip
        b.emit(0xDD, 0x5E, o); b.emit(0xDD, 0x56, o + 1)  # ld e,(ix+o); ld d,(ix+o+1)
        b.add_hl_de(); b.jr(f'DE{k}')            # 01: +1
        b.label(f'DN{k}')
        b.add_a_a()
        b.emit(0xDD, 0x5E, o); b.emit(0xDD, 0x56, o + 1)
        b.jr_nc(f'DM{k}')
        b.or_a(); b.sbc_hl_de(); b.jr(f'DE{k}')  # 11: -1
        b.label(f'DM{k}')
        b.sbc_hl_de(); b.or_a(); b.sbc_hl_de()   # 10: -2 (carry clear here)
        b.label(f'DE{k}')
    b.ld_de_nn(8); b.emit(0xDD, 0x19)           # add ix,de
    b.ex_af_af(); b.dec_a(); b.jr_z('DREND')
    b.ex_af_af(); b.jp('DBYTE')
    b.label('DREND')
    b.ld_a_mem_label('D_SHIFT'); b.or_a(); b.jr_z('DNOSH')
    b.sra_h(); b.rr_l(); b.sra_h(); b.rr_l()
    b.label('DNOSH')
    b.ex_de_hl()
    b.ld_hl_mem_label('D_OUT')
    b.ld_hl_e(); b.inc_hl(); b.ld_hl_d(); b.inc_hl()
    b.ld_mem_label_hl('D_OUT')
    b.ld_a_mem_label('D_ROWS'); b.dec_a(); b.ld_mem_label_a('D_ROWS')
    b.jp_nz('DROW')
    b.ret()

    # === ReLU stubs ===
    for i in range(num_layers - 1):
        out_size = layer_sizes[i + 1]
        buf_name = 'BUF_A' if ((i + 1) % 2 == 1) else 'BUF_B'

        b.label(f'RELU{i+1}')
        b.ld_hl_label(buf_name)
        b.ld_b_n(out_size if out_size <= 255 else 0)
        if i == num_layers - 2:
            pass
        else:
            b.jr('RELU')

    b.label('RELU')
    b.ld_e_hl()
    b.inc_hl()
    b.ld_d_hl()
    b.bit_7_d()
    b.jr_z('RPOS')
    b.dec_hl()
    b.xor_a()
    b.ld_hl_a()
    b.inc_hl()
    b.ld_hl_a()
    b.label('RPOS')
    b.inc_hl()
    b.djnz('RELU')
    b.ret()

    # === ARGMAX ===
    b.label('ARGMAX')
    b.ld_hl_label('OUTBUF')
    b.ld_e_hl()
    b.inc_hl()
    b.ld_d_hl()
    b.inc_hl()
    b.ld_mem_label_de('MAXV')
    b.xor_a()
    b.ld_mem_label_a('MAXI')
    b.ld_b_n(output_size - 1)
    b.ld_c_n(1)

    b.label('AMLP')
    b.ld_e_hl()
    b.inc_hl()
    b.ld_d_hl()
    b.inc_hl()
    b.push_hl()
    b.ld_hl_mem_label('MAXV')
    b.push_de()
    b.or_a()
    b.ex_de_hl()
    b.sbc_hl_de()
    b.pop_de()
    b.jp_m('AMSK')
    b.jr_z('AMSK')
    b.ld_mem_label_de('MAXV')
    b.ld_a_c()
    b.ld_mem_label_a('MAXI')

    b.label('AMSK')
    b.pop_hl()
    b.inc_c()
    b.djnz('AMLP')
    b.ld_a_mem_label('MAXI')
    b.ld_mem_label_a('RESULT')
    b.ret()

    if answers:
        # === Allowed answers ===
        # ANSTBL: per answer, a word pointer to its text (model character
        # indices ending in EOS) and a byte that says if it is still possible.
        def jp_cc(op, label):
            b.emit(op); b.fixup_word(label)

        b.label('ANS_RESET')
        b.xor_a(); b.ld_mem_label_a('STEP')
        b.ld_ix_label('ANSTBL'); b.ld_b_n(len(answers)); b.ld_de_nn(3)
        b.label('AR_LP')
        b.emit(0xDD, 0x36, 2, 1)                 # ld (ix+2),1
        b.emit(0xDD, 0x19)                       # add ix,de
        b.djnz('AR_LP')
        b.ret()

        # ALLOWED[c] = 1 for the next character of every live answer;
        # NALLOW = how many different ones, LASTC = one of them.
        b.label('ANS_CANDS')
        b.ld_hl_label('ALLOWED'); b.ld_b_n(output_size); b.xor_a()
        b.label('AC_CLR')
        b.ld_hl_a(); b.inc_hl(); b.djnz('AC_CLR')
        b.ld_mem_label_a('NALLOW')
        b.ld_ix_label('ANSTBL'); b.ld_b_n(len(answers))
        b.label('AC_LP')
        b.emit(0xDD, 0x7E, 2)                    # ld a,(ix+2)
        b.or_a(); b.jr_z('AC_NX')
        b.ld_l_ixd(0); b.ld_h_ixd(1)
        b.ld_a_mem_label('STEP'); b.ld_e_a(); b.ld_d_n(0); b.add_hl_de()
        b.ld_e_hl()
        b.ld_hl_label('ALLOWED'); b.add_hl_de()
        b.ld_a_hl(); b.or_a(); b.jr_nz('AC_NX')
        b.emit(0x36, 1)                          # ld (hl),1
        b.ld_a_e(); b.ld_mem_label_a('LASTC')
        b.ld_hl_label('NALLOW'); b.emit(0x34)    # inc (hl)
        b.label('AC_NX')
        b.ld_de_nn(3); b.emit(0xDD, 0x19)        # add ix,de
        b.djnz('AC_LP')
        b.ret()

        # Drop the answers whose character at STEP is not RESULT; STEP++.
        b.label('ANS_PRUNE')
        b.ld_ix_label('ANSTBL'); b.ld_b_n(len(answers))
        b.label('AP_LP')
        b.emit(0xDD, 0x7E, 2); b.or_a(); b.jr_z('AP_NX')
        b.ld_l_ixd(0); b.ld_h_ixd(1)
        b.ld_a_mem_label('STEP'); b.ld_e_a(); b.ld_d_n(0); b.add_hl_de()
        b.ld_a_mem_label('RESULT'); b.cp_hl(); b.jr_z('AP_NX')
        b.emit(0xDD, 0x36, 2, 0)                 # ld (ix+2),0
        b.label('AP_NX')
        b.ld_de_nn(3); b.emit(0xDD, 0x19)
        b.djnz('AP_LP')
        b.ld_hl_label('STEP'); b.emit(0x34)      # inc (hl)
        b.ret()

        # Signed argmax of OUTBUF over the allowed characters only.
        b.label('ARGMAX_ALLOWED')
        b.ld_ix_label('OUTBUF'); b.ld_hl_label('ALLOWED')
        b.ld_c_n(0); b.ld_b_n(output_size)
        b.xor_a(); b.ld_mem_label_a('HAVE')
        b.label('AA_LP')
        b.ld_a_hl(); b.or_a(); b.jr_z('AA_NX')
        b.emit(0xDD, 0x5E, 0); b.emit(0xDD, 0x56, 1)   # de = value
        b.ld_a_mem_label('HAVE'); b.or_a(); b.jr_z('AA_TAKE')
        b.push_hl()
        b.ld_hl_mem_label('MAXV'); b.ex_de_hl()        # hl = value, de = max
        b.or_a(); b.sbc_hl_de()
        b.pop_hl()
        b.jr_z('AA_NX')                                # ties: keep the first
        jp_cc(0xEA, 'AA_OVF')                          # jp pe
        jp_cc(0xFA, 'AA_NX')                           # jp m: smaller
        b.jr('AA_TAKE2')
        b.label('AA_OVF')
        jp_cc(0xF2, 'AA_NX')                           # jp p: smaller
        b.label('AA_TAKE2')
        b.emit(0xDD, 0x5E, 0); b.emit(0xDD, 0x56, 1)
        b.label('AA_TAKE')
        b.ld_mem_label_de('MAXV')
        b.ld_a_c(); b.ld_mem_label_a('RESULT')
        b.ld_a_n(1); b.ld_mem_label_a('HAVE')
        b.label('AA_NX')
        b.inc_hl(); b.inc_ix(); b.inc_ix(); b.inc_c()
        b.djnz('AA_LP')
        b.ret()

    if abstain:
        # HL = best - runner-up among the allowed characters: hide the
        # winner from ALLOWED, run the argmax again, then put it back.
        b.label('MARGIN')
        b.ld_hl_mem_label('MAXV'); b.push_hl()
        b.ld_a_mem_label('RESULT'); b.push_af()
        b.ld_hl_label('ALLOWED'); b.ld_e_a(); b.ld_d_n(0); b.add_hl_de()
        b.ld_hl_n(0)
        b.call('ARGMAX_ALLOWED')
        b.pop_af(); b.ld_mem_label_a('RESULT')
        b.ld_hl_label('ALLOWED'); b.ld_e_a(); b.ld_d_n(0); b.add_hl_de()
        b.ld_hl_n(1)
        b.ld_hl_mem_label('MAXV'); b.ex_de_hl()        # de = runner-up
        b.pop_hl(); b.ld_mem_label_hl('MAXV')         # hl = best
        b.or_a(); b.sbc_hl_de()
        b.ret()

    # === TOKENIZE (query into first 128 buckets) ===
    b.label('TOKENIZE')
    # Clear first 128 buckets of TOKBUF
    b.ld_hl_label('TOKBUF')
    b.ld_de_label('TOKBUF')
    b.inc_de()
    b.ld_bc_nn(nq * 2 - 1)
    b.ld_a_n(0)
    b.ld_hl_a()
    b.ldir()

    # Get input from INPBUF
    b.ld_a_mem_label('INPLEN')
    b.or_a()
    b.jp_z('TOK_DONE')
    b.ld_mem_label_a('TOKLEN')

    b.ld_de_label('INPBUF')

    # Skip leading spaces
    b.label('TOK_SKIP_SPACE')
    b.ld_a_mem_label('TOKLEN')
    b.or_a()
    b.jp_z('TOK_DONE')
    b.ld_a_de()
    b.cp_n(ord(' '))
    b.jr_nz('TOK_START')
    b.inc_de()
    b.ld_a_mem_label('TOKLEN')
    b.dec_a()
    b.ld_mem_label_a('TOKLEN')
    b.jr('TOK_SKIP_SPACE')

    b.label('TOK_START')
    b.ld_a_n(ord(' '))
    b.ld_mem_label_a('TOKC1')
    b.ld_a_de()
    b.cp_n(ord('A'))
    b.jr_c('TOK_FIRST_LOW')
    b.cp_n(ord('Z') + 1)
    b.jr_nc('TOK_FIRST_LOW')
    b.add_a_n(0x20)
    b.label('TOK_FIRST_LOW')
    b.ld_mem_label_a('TOKC2')
    b.inc_de()
    b.ld_a_mem_label('TOKLEN')
    b.dec_a()
    b.ld_mem_label_a('TOKLEN')

    b.label('TOK_LOOP')
    b.ld_a_mem_label('TOKLEN')
    b.or_a()
    b.jr_z('TOK_TRAIL')
    b.ld_a_de()
    b.cp_n(ord('A'))
    b.jr_c('TOK_LOW1')
    b.cp_n(ord('Z') + 1)
    b.jr_nc('TOK_LOW1')
    b.add_a_n(0x20)
    b.label('TOK_LOW1')
    b.ld_mem_label_a('TOKC3')
    b.call('TOK_HASH')
    b.ld_a_mem_label('TOKC2')
    b.ld_mem_label_a('TOKC1')
    b.ld_a_mem_label('TOKC3')
    b.ld_mem_label_a('TOKC2')
    b.inc_de()
    b.ld_a_mem_label('TOKLEN')
    b.dec_a()
    b.ld_mem_label_a('TOKLEN')
    b.jr('TOK_LOOP')

    b.label('TOK_TRAIL')
    b.ld_a_n(ord(' '))
    b.ld_mem_label_a('TOKC3')
    b.call('TOK_HASH')
    b.jr('TOK_DONE')

    # === TOK_HASH ===
    b.label('TOK_HASH')
    b.push_de()
    b.ld_a_mem_label('TOKC1')
    b.ld_l_a()
    b.ld_h_n(0)
    b.push_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.pop_de()
    b.or_a()
    b.sbc_hl_de()
    b.ld_a_mem_label('TOKC2')
    b.ld_c_a()
    b.ld_b_n(0)
    b.add_hl_bc()
    b.push_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.add_hl_hl()
    b.pop_de()
    b.or_a()
    b.sbc_hl_de()
    b.ld_a_mem_label('TOKC3')
    b.ld_c_a()
    b.ld_b_n(0)
    b.add_hl_bc()

    # bucket = hash & (nq - 1)
    if nq <= 256:
        b.ld_a_l(); b.and_n(nq - 1); b.ld_l_a(); b.ld_h_n(0)
    else:
        b.ld_a_h(); b.and_n((nq - 1) >> 8); b.ld_h_a()

    # TOKBUF[bucket] += 32
    b.add_hl_hl()
    b.push_de()
    b.ld_de_label('TOKBUF')
    b.add_hl_de()
    b.ld_e_hl()
    b.inc_hl()
    b.ld_d_hl()
    b.ld_bc_nn(32)
    b.ex_de_hl()
    b.add_hl_bc()
    b.ex_de_hl()
    b.ld_a_d()
    b.ld_hl_a()
    b.dec_hl()
    b.ld_a_e()
    b.ld_hl_a()
    b.pop_de()
    b.pop_de()
    b.ret()

    b.label('TOK_DONE')
    b.ret()

    # === DATA ===
    # Character table (dynamic size based on charset)
    b.label('CHARTBL')
    for c in charset:
        if c == '\x00':
            b.db(0)  # EOS
        else:
            b.db(ord(c))

    # Variables
    if answers:
        index = {c: i for i, c in enumerate(charset)}
        b.label('STEP'); b.db(0)
        b.label('NALLOW'); b.db(0)
        b.label('LASTC'); b.db(0)
        b.label('HAVE'); b.db(0)
        if abstain:
            b.label('FIRSTD'); b.db(0)
        b.label('ALLOWED'); b.ds(output_size)
        b.label('ANSTBL')
        for k in range(len(answers)):
            b.emit(0x00, 0x00); b.fixups.append((len(b.code) - 2, f'ANS{k}', 'abs'))
            b.db(1)
        for k, text in enumerate(answers):
            missing = sorted(set(c for c in text if c not in index))
            if missing:
                raise SystemExit(f"Answer {text!r} uses characters not in the charset: {missing}")
            b.label(f'ANS{k}')
            b.db(*[index[c] for c in text], eos_idx)
    if abstain:
        b.label('ABSTXT'); b.db(*[ord(c) for c in abstain], 0)
    b.label('D_W'); b.dw(0)
    b.label('D_IN'); b.dw(0)
    b.label('D_INIT'); b.dw(0)
    b.label('D_OUT'); b.dw(0)
    b.label('D_NB'); b.db(0)
    b.label('D_ROWS'); b.db(0)
    b.label('D_SHIFT'); b.db(0)
    b.label('MAXV'); b.dw(0)
    b.label('MAXI'); b.db(0)
    b.label('RESULT'); b.db(0)
    b.label('GENCNT'); b.db(0)
    b.label('TOKLEN'); b.db(0)
    b.label('TOKC1'); b.db(0)
    b.label('TOKC2'); b.db(0)
    b.label('TOKC3'); b.db(0)
    b.label('CTXPOS'); b.db(0)
    b.label('CTXN'); b.db(0)
    b.label('CTXCHARS'); b.ds(8)  # Last 8 output characters

    # Input buffer
    b.label('INPLEN'); b.db(0)
    b.label('INPBUF'); b.ds(62)

    # Buffers
    # The query buckets are only read by QPRE, once per question, before any
    # hidden layer runs: BUF_A and BUF_B can live in the same bytes.
    max_hidden = max(layer_sizes[1:-1]) if len(layer_sizes) > 2 else layer_sizes[1]
    if nq * 2 >= 4 * max_hidden:
        b.label('TOKBUF'); b.label('BUF_A'); b.ds(max_hidden * 2)
        b.label('BUF_B'); b.ds(max_hidden * 2)
        b.ds(nq * 2 - 4 * max_hidden)
        b.label('TOKCTX'); b.ds(256)
        b.label('QB'); b.ds(layer_sizes[1] * 2)
    else:
        b.label('TOKBUF'); b.ds(nq * 2)          # query buckets * 2 bytes
        b.label('TOKCTX'); b.ds(256)             # 128 context buckets * 2 bytes
        b.label('QB'); b.ds(layer_sizes[1] * 2)  # bias1 + query part of layer 1
        b.label('BUF_A'); b.ds(max_hidden * 2)
        b.label('BUF_B'); b.ds(max_hidden * 2)
    b.label('OUTBUF'); b.ds(output_size * 2)

    # Weights and biases
    w1 = params[f'{layer_names[0]}_weight']
    b.label('WQ1'); b.db(*pack_fast_weights(w1[:, :nq]))
    b.label('WC1'); b.db(*pack_fast_weights(w1[:, nq:]))
    for i in range(num_layers):
        if i > 0:
            b.label(f'WTS{i+1}')
            b.db(*packed_weights[i])

        b.label(f'BIAS{i+1}')
        for v in biases[i]:
            b.dw(int(v) & 0xFFFF)

    return b


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Build Z80 autoregressive .TAP for ZX Spectrum')
    parser.add_argument('--model', '-m', type=str, default='command_model_autoreg.pt',
                        help='Model file to load')
    parser.add_argument('--output', '-o', type=str, default='CHAT.TAP',
                        help='Output .TAP file')
    parser.add_argument('--answers', '-a', type=str, default=None,
                        help='Text file with the allowed answers, one per line: '
                             'the output is constrained to them')
    parser.add_argument('--abstain', type=str, default=None,
                        help='With --answers: text to print instead of an answer when the '
                             'network is unsure at its first decision')
    parser.add_argument('--query-buckets', type=int, default=128,
                        help='query trigram buckets (power of two, default 128); the model input must be this + 128')
    parser.add_argument('--margin', type=int, default=20,
                        help='With --abstain: minimum lead of the winner over the runner-up')
    args = parser.parse_args()
    if args.abstain and not args.answers:
        parser.error('--abstain needs --answers')

    print("Building ZX Spectrum CHAT.TAP...\n")

    answers = None
    if args.answers:
        with open(args.answers) as f:
            answers = [l.strip().upper() for l in f if l.strip()]
        print(f"Constrained to {len(answers)} answers")

    b = build_autoreg(args.model, answers, args.abstain.upper() if args.abstain else None, args.margin, args.query_buckets)

    # Show key addresses
    print("\nKey addresses:")
    for name in ['START', 'GENERATE', 'LAYER', 'ARGMAX', 'TOKENIZE', 'UPDATE_CTX', 'CHARTBL']:
        if name in b.labels:
            print(f"  {name}: {b.labels[name]:04X}h")

    # Resolve labels
    b.resolve()

    # From ORG_ADDR the block must end below the UDGs (0xFF58) on a 48K
    end = ORG_ADDR + len(b.code)
    if end > 0xFF58:
        raise SystemExit(f"Too big for a 48K: ends at {end:#06x}, {end - 0xFF58} bytes past 0xFF58. "
                         "Use smaller hidden layers or fewer answers.")

    # Build TAP file
    print(f"\nBuilding TAP file...")
    tap_data = bytearray()

    # BASIC loader, then header block
    tap_data.extend(build_tap_loader(ORG_ADDR))
    header = build_tap_header("CHAT", ORG_ADDR, len(b.code))
    tap_data.extend(header)

    # Data block
    data = build_tap_data(b.code)
    tap_data.extend(data)

    # Save TAP file
    with open(args.output, 'wb') as f:
        f.write(tap_data)

    print(f"Total code size: {len(b.code)} bytes ({len(b.code)/1024:.1f} KB)")
    print(f"TAP file size: {len(tap_data)} bytes")
    print(f"Saved to {args.output}")
    print(f"\nLoad in ZX Spectrum with: LOAD \"\" (the BASIC loader runs it)")
