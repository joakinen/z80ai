# ZX Spectrum 48K Support

This document describes how to build and run Z80-μLM on a ZX Spectrum 48K.

## Overview

The ZX Spectrum 48K port adapts the CP/M version to use ZX Spectrum ROM routines and memory layout. The resulting TAP files can be loaded in emulators or transferred to real hardware.

## Key Differences from CP/M Version

### Memory Layout
- **Origin Address**: 0x6000 (24576) instead of 0x0100
- Code, buffers and weights take about 40 KB, so they cannot start at 0x8000
  (that runs past 0xFFFF). From 0x6000 they end just below the UDGs at 0xFF58.
- The TAP starts with a small BASIC loader: `CLEAR 24575: LOAD "" CODE: RANDOMIZE USR 24576`

### I/O Routines
- **Character Output**: RST 0x10 (ROM print routine) instead of BDOS
- **Keyboard Input**: ROM routine at 0x10A8 (KEY_INPUT)
- **Screen Management**: ROM CLS at 0x0DAF

### File Format
- Generates `.TAP` files instead of `.COM` files
- TAP format includes header and data blocks with checksums
- Compatible with most ZX Spectrum emulators and tape interfaces

## Building for ZX Spectrum

### Prerequisites
- Python 3.6+
- NumPy
- PyTorch (only needed for `.pt` files; not required for `.npz`)
- Trained model file (`.pt` or `.npz`)

### Build Script

Use `buildz80tap.py` to build TAP files:

```bash
./buildz80tap.py --model command_model_autoreg.pt --output CHAT.TAP
```

Options:
- `-m, --model`: Path to trained model file (default: `command_model_autoreg.pt`)
- `-o, --output`: Output TAP filename (default: `CHAT.TAP`)

### Example: Building tinychat

```bash
cd examples/tinychat
./run-zx.sh
```

This will:
1. Decompress training data
2. Train the model with `feedme.py`
3. Build the TAP file with `buildz80tap.py`
4. Output: `CHAT.TAP`

### Example: Building guess game

```bash
cd examples/guess
./run-zx.sh
```

Outputs: `GUESS.TAP`

## Loading and Running

### In an Emulator

Most ZX Spectrum emulators support TAP files:

1. **FUSE** (Free Unix Spectrum Emulator):
   ```bash
   fuse --tape CHAT.TAP
   ```
   Then in BASIC type `LOAD ""` (the loader runs the program).

2. **ZEsarUX**:
   - File → Load binary file → Select CHAT.TAP
   - Or use Smart Load feature

3. **Speccy** (Windows):
   - File → Open → Select CHAT.TAP
   - F3 to start tape

### On Real Hardware

Transfer TAP files to real ZX Spectrum using:

1. **TZXDuino**: Audio cassette interface
2. **DivMMC/DivIDE**: SD card interface
3. **ZX Interface 1**: Microdrive or tape interface
4. **Audio Cable**: Convert TAP to WAV and play through audio

### Loading Instructions

Type `LOAD ""` and start the tape. The BASIC loader reserves memory with
`CLEAR`, loads the code at 24576 and runs it.

The program will:
1. Clear the screen
2. Display a `>` prompt
3. Wait for input

### Usage

**Interactive Chat Mode**:
```
> hello
HI
> are you visible
YES
> what is your name
BOT
> !
```

Type `!` to exit back to BASIC.

## Constrained answers

When the model should only ever say a fixed set of sentences, pass them to
the builder, one per line:

```bash
./buildz80tap.py -m model.pt --answers answers.txt -o CHAT.TAP
```

At each step only characters that continue one of the answers still possible
can win, so the output is always one of them, never a garbled mix. Once a
single answer is left the rest is printed without running the network, which
makes whole answers several times faster. The answers take memory: the
builder stops with an error if the result does not fit a 48K.

Train for it with the same file:

```bash
./feedme.py --answers answers.txt --hidden-sizes 256,192,96 -o model.pt < pairs.txt
```

With `--answers`, training keeps only the steps where the decoder has a real
choice (more than one allowed character) and computes the loss over the
allowed characters only, which is what the Z80 does when decoding. The
network still writes letter by letter; it just spends its capacity on the
letters that decide which answer comes out.

## Technical Details

### Memory Usage

For the tinychat model (256→256→192→128→40) the CODE block is about 40 KB
from 0x6000: some 4 KB of code, variables and buffers (input, trigram
buckets, the precomputed query part of layer 1, activations), then about
36 KB of 2-bit weights. It ends near 0xFF40, so this is close to the largest
model that fits a 48K; a bigger one needs smaller hidden layers.

### Performance

Measured with `zxbench.py` (3.5 MHz, no memory contention) on tinychat:
- **About 2.2 seconds per character**, plus one more step to decide the
  answer has ended: a two-letter answer takes about 7 seconds.
- A real 48K is somewhat slower, because part of the code and buffers sit in
  contended memory (0x4000-0x7FFF).

```bash
./zxbench.py CHAT.TAP "hello" "what is your name"
```

`zxbench.py` is a small Z80 interpreter that runs the CODE block, stubs the
ROM calls and counts T-states. It is also a quick way to check that a change
gives the same answers.

### Compatibility

**Tested on**:
- JSSpeccy 3 (48K) with real-speed tape loading
- `zxbench.py`

Not yet tested on real hardware in this fork.

**Should work on**:
- ZX Spectrum 128K (48K mode)
- ZX Spectrum +2/+2A/+3 (48K mode)
- Pentagon 128

**Not compatible with**:
- ZX Spectrum 16K (insufficient memory)
- QL or other Sinclair systems (different architecture)

## Limitations

### Compared to CP/M Version

1. **No command-line arguments**: Always starts in interactive mode
2. **Keyboard handling**: Uses ZX Spectrum keyboard matrix
   - May differ slightly from CP/M keyboard behavior
   - ENTER key handling is native to ZX Spectrum
3. **Character set**: Limited to ZX Spectrum printable characters
4. **No file I/O**: Models must be embedded at compile time

### General Limitations

Same as CP/M version:
- Maximum 50 characters per response
- Trigram encoding limitations (word order insensitive)
- 2-bit quantized weights (limited expressiveness)
- Small model capacity

## Optimization Tips

### Model Size

To fit larger models or reduce memory usage:

1. **Reduce hidden layer sizes**:
   ```python
   # In feedme.py or training script
   hidden_sizes = [128, 96]  # Instead of [192, 128]
   ```

2. **Simplify architecture**:
   ```python
   hidden_sizes = [128]  # Single hidden layer
   ```

3. **Reduce charset**:
   - Remove uncommon characters
   - Keep only uppercase + space + punctuation

### Speed

`buildz80tap.py` keeps the weights packed at 2 bits, re-encoded so the inner
loop decodes each one with two `ADD A,A` and skips zero weights (about 70% of
them) in 27 T-states. The query half of layer 1 is computed once per question.

The skip-list format of `buildfastz80com.py` would be faster still, but it
needs about 5 KB more and does not fit a 48K with this model: it would need
a 128K (paging) or smaller hidden layers.

## Troubleshooting

### "Out of Memory" during build

- Reduce model size (fewer/smaller hidden layers)
- Reduce charset size
- Use Python with more available RAM

### TAP file won't load

- Verify TAP file integrity
- Try different emulator
- Check file wasn't corrupted during transfer

### Program crashes on run

- Load with `LOAD ""` so the BASIC loader runs `CLEAR 24575` first
- Check model was built correctly
- Verify sufficient memory (48K required)

### Garbled output

- Character set mismatch
- ROM routine compatibility issue
- Try rebuilding TAP file

### No input response

- Check keyboard input routine
- Emulator keyboard mapping may differ
- Try real hardware if using emulator

## Building from Scratch

Complete workflow from training to TAP:

```bash
# 1. Generate training data (example: tinychat)
cd examples/tinychat
python3 genpairs.py > training-data.txt

# 2. Train model
cat training-data.txt | ../../feedme.py

# 3. Build ZX Spectrum TAP
../../buildz80tap.py -m command_model_autoreg.pt -o CHAT.TAP

# 4. Test in emulator
fuse --tape CHAT.TAP
```

## Further Reading

- [ZX Spectrum TAP Format](https://sinclair.wiki.zxnet.co.uk/wiki/TAP_format)
- [ZX Spectrum ROM Routines](https://skoolkid.github.io/rom/)
- [Z80 Programming](http://www.z80.info/)
- Main README: [README.md](README.md)
- Training guide: [TRAINING.md](TRAINING.md)

## License

Same as main project: MIT or Apache-2.0

## Abstaining when unsure (`--abstain`)

With `--answers`, the network always picks one of the allowed answers, even
for questions that have nothing to do with them. At the first decision the
gap between the winning character and the runner-up is a usable measure of
doubt. `--abstain TEXT` prints `TEXT` instead of an answer when that gap is
below `--margin` (default 20):

    python buildz80tap.py -m model.pt -a answers.txt --abstain "I CANNOT KNOW" --margin 20

It costs one extra argmax pass and a subtraction on the Z80. Without
`--abstain` the build is byte-for-byte the same as before.

## More query buckets (`--query-buckets`)

The query is hashed into 128 buckets by default, so different trigrams often
share a bucket and the network cannot tell them apart. `--query-buckets N`
(a power of two, from 128 to 2048) hashes the query into `N` buckets instead;
the context keeps its 128. The model's input layer must have `N + 128` inputs,
and it must have been trained with the same hash (`h = h*31 + c` over 16 bits,
then `h mod N`). `feedme.py` trains with 128; to try more buckets, the query
encoder has to use the same `N`.

    python buildz80tap.py -m model.npz -a answers.txt --query-buckets 512

More buckets cost `N × first hidden layer` more weights, so on a 48K the
hidden layers have to shrink to make room: 512 buckets with hidden layers of
160, 128 and 96 take about the same space as 128 buckets with 256, 192 and 96.
To fit, the query bucket buffer, which is only read once per question to
precompute the query part of layer 1, shares its bytes with the activation
buffers when it is large enough. Speed per character barely changes: the
query part is computed once, and only the context part runs at each step.

With the default of 128 the build is byte-for-byte the same as before.
