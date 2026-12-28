# Numerics profile `nvcr.fx.v2`

Status: draft. Frozen once any published stream uses it. Where an implementation (including
NVCR's CPU reference) disagrees with this document, the implementation is wrong.

The profile is [`nvcr.fx.v1`](numerics-fx-v1.md) plus layers that multiply 8-bit weights by 8-bit
numbers, which small GPUs do several times faster. A network must be converted to these layers, with
or without training; its programs for `nvcr.fx.v1` do not become faster under this profile.

---

## 1. Identity

| Field | Value |
|---|---|
| Id | `nvcr.fx.v2` |
| Owner | NVCR (`include/nvcr/numerics/profiles.hpp`: `nvcr::numerics::fx_v2`) |
| Defines | the integer result of every op of `nvcr.fx.v1` and of Section 4, and when a stage must fail (Section 5) |
| Program format | `nvcr.fx-program.v1`, with the additions of Section 6 |
| Version rule, claim rule | those of `nvcr.fx.v1` |

A stream under this profile may have stages whose programs are for `nvcr.fx.v1`. A stream under
`nvcr.fx.v1` must not have one whose program is for `nvcr.fx.v2`.

---

## 2. Numbers

Every tensor has one of three types. All are integers; what an integer stands for is the
exporter's business, because each op's parameters contain it.

| Type | Range | Use |
|---|---|---|
| `int32` | as in `nvcr.fx.v1` | tensors between stages, entropy parameters |
| `wide` | −2032 … 2047 | the sums that a block passes on. The **upper byte** of a wide number `v` is `floor(v / 16)`, from −127 to 127 |
| `byte` | −128 … 127 | inputs of layers |

Codecs pass `int32` tensors only.

---

## 3. Notation

Sums of products are exact integers. What follows them is a short chain of IEEE 754 binary32
operations. Each is rounded once, to nearest with ties to even, and subnormal numbers are kept, so
the chain has one result everywhere. An implementation must not reorder, fuse or split them.

- `fma(a, b, c)` is `a · b + c`, rounded once. `float(i)` is the integer `i`, rounded once.
- `W = 12582912 = 1.5 · 2^23`, whose bits are `0x4B400000`.
- `number(i)`: the binary32 number whose bits are `0x4B400000 + i`. That is `W + i` for `|i| ≤ 2^22`; larger
  `i`, which a trained network does not reach, still give a finite number.
- `integer(v)`: the bits of `v` minus `0x4B400000`, as a signed 32-bit integer.
- `unit(v) = min(max(v, 0), 1)`.

Results of layers are numbers from 0 to 1 until the last step, which makes them integers:

- `byte(v) = integer(fma(unit(v), 255, W − 128))`
- `wide(v) = floor(integer(fma(unit(v), 65279, W − 32512)) / 16)`

---

## 4. Ops

`p` is a position, `R` the `wide` residual inputs. Parameters are per row `o` unless something else is said.

### 4.1 `gemm8`: 1×1 convolution on bytes

Input `X` with `K ≤ 8192` channels of type `byte` or `wide`; weights `w[o][k]` from −128 to 127. The type of
the output and the parameters decide between three forms.

**Linear layer**, output `wide`, with 0 to 2 residuals of the output's size:

1. `s = Σ_k w[o][k] · x[k][p]`, where `x` is `X`, or its upper byte if `X` is wide.
2. `v = fma(number(s), factor[o], constant[o])`.
3. For each residual `r` in turn: `v = fma(float(16 · R_r[o][p]), ratio[r][o], v)`.
4. `Y[o][p] = wide(v)`.

**Activated layer**, output `byte`, with a `slope`, no residuals, and groups of `G ∈ {1, 2, 4}` adjacent rows:

1. `s` and `v` as above for each row of the group.
2. The activation, a formula in place of WSiLU's table: `a = |v|`, `t = unit(fma(a, slope, 1))`, `t = t · t`,
   `z = fma(a, fma(−t, t, 1), v)`. For `slope = −0.5905` this is close to `2 · WSiLU(v)`.
3. `z` of the group's rows, added one after the other from the first.
4. `Y[o'][p] = byte(fma(sum, scale[e], offset[e]))`, where `e = floor(first row of the group / 16)`: 16 rows share both.

**Last layer** of a network, output `byte` or `int32`, without a slope or residuals:

1. `s = Σ_k w[o][k] · X[k][p]` over all bits of `X`. For an output of bytes `X` must be wide.
2. `v = fma(float(s), factor[o], constant[o])`.
3. `Y[o][p] = byte(v)`, or for `int32` the integer nearest to `min(max(v, −2^30), 2^30)`, ties to even.

A last layer may have one more input, an `int32` tensor of one channel and one position. It selects one of
several sets of factors and constants, and of weights if there are as many sets of them.

### 4.2 `depthwise8`: 3×3, stride 1, on bytes

`Y[c][p] = byte(fma(number(Σ_{i,j} w[c][i][j] · X[c][p + (i−1, j−1)]), factor[c], constant[c]))`. Outside the picture `X`
is `outside[c]`, a byte.

### 4.3 `rescale`

`v = fma(float(x), factor[c], constant[c])`, where `x` is `X[c][p]`, or `16 · X[c][p]` if `X` is wide. The result is
`byte(v)`, `wide(v)`, or for `int32` `integer(min(max(v, −4194303), 4194303) + W)`, the addition rounded as always. A second
input like the one in 4.1 selects one of several rows of factors and constants.

### 4.4 Pictures

- `from_pixels(f)`, `f ∈ {4, 8, 16}`: an `int32` picture with numbers from 0 to 255 becomes `byte`: channel `f² · j + f · r + c` at
  `(y, x)` is pixel `(f · y + r, f · x + c)` of plane `j`, minus 128. The picture is a multiple of `f` high and wide.
- `pixels(f)`: the reverse. Of each `byte` input, channels `starts[j] … starts[j] + f² − 1` become one `int32` plane, plus 128.
- `pad(m)`: an `int32` picture, as high and wide as the next multiples of `m`. The last row and column repeat.

### 4.5 Moving bytes and wide numbers

These ops of `nvcr.fx.v1` also take the new types:

| Op | Types |
|---|---|
| `crop_like` | any; only the size of the second input matters |
| `pixel_shuffle`, `pixel_unshuffle` | `byte` |
| `im2col` | `byte`, `wide`; the number outside the picture is `outside[c]` of input channel `c` |
| `concat` | to `wide` from wide inputs; to `byte` from byte and wide inputs, of the latter the upper byte. The first input has a multiple of 32 channels |

All other ops of `nvcr.fx.v1` take and make `int32` only.

---

## 5. Failure

A stage fails in the cases of `nvcr.fx.v1`, and

- in `from_pixels`, when a number is not from 0 to 255;
- when the input that selects a set or a row (4.1, 4.3) is outside the table.

The other ops of Section 4 cannot fail: they saturate.

---

## 6. Programs

The format is `nvcr.fx-program.v1` with `"profile": "nvcr.fx.v2"`. A tensor has a `"type"`: `"int32"` (default), `"wide"`
or `"byte"`. Weights are `int8`, factors, constants, ratios, slopes, scales and offsets `float32`.

| `op` | inputs | fields |
|---|---|---|
| `gemm8` | x, then 0–2 residuals or 1 index | `in_channels`, `out_channels` (before grouping), `group`, `weights` `[sets or 1][out][in]`, `factor` and `constant` `[sets][out]`; linear with residuals: `ratio` `[residuals][out]`; activated: `slope` `[1]`, `scale` and `offset` `[out / 16, rounded up]` |
| `depthwise8` | x | `weights` `[c][3][3]`, `factor`, `constant`, `outside` int8 `[c]` |
| `rescale` | x, then 0–1 index | `factor`, `constant` `[rows][c]` |
| `pixels` | 1–64 tensors with the same channels | `factor`, `starts` int32, multiples of 16 |
| `from_pixels`, `pad` | x | `factor` |
| `im2col` on bytes or wide numbers | x | also `outside` int32 `[c]` |

**Load-time refusals**, besides those of `nvcr.fx.v1`:

- a type or op of this profile in a program for `nvcr.fx.v1`;
- tensors of other types than Section 4 names, or parameters whose size does not match;
- a factor, constant, ratio, slope, scale or offset that is not a finite number of magnitude `≤ 2^30`.

With these bounds, every sum of Section 4 fits in 32 bits and every binary32 result is finite.

A bundle can also have a stage that is **not** normative as such a program, for its speed
([`cuda-bundle.md`](cuda-bundle.md)). A codec may pass it `float16` tensors: a number `f` there is the `int32` number
`f · 2^fa`, rounded to nearest.

---

## 7. Conformance suite

1. **Per-op vectors** on hand-computed values: both ends of every range, ties, sixteenths that are cut off, the edge of the
   activation, positions outside the picture (`tests/fx_reference_tests.cpp`, `tests/fx_program_tests.cpp`).
2. **Random programs** for every shape of layer that an implementation treats differently, with parameters that spread the
   results over the whole range, against the CPU reference (`tests/fx_cases.hpp`, run by `tests/fx_cuda_tests.cpp` and `tests/fx_vulkan_tests.cpp`).
3. **Whole stages** of a trained network on seeded inputs (`nvcr_fx_cuda_tests <bundle>`, `nvcr_fx_vulkan_tests <bundle>`).

A provider passes only if every value is the same and every failure fails.
