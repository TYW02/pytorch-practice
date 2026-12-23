# PyTorch IDE — Tensor Quest

An interactive, VS Code-style HTML/JS fill-in-the-blank game that teaches PyTorch syntax and tensor thinking from scratch—building from basic tensor creation up to Causal Masked Self-Attention.

## Running the Game

Open `index.html` directly in any modern browser (no build step or backend required). Progress is saved automatically in `localStorage`.

## Controls

- `Tab` / `Shift+Tab` — Jump between inline blanks
- `Ctrl+Enter` — Run & check code
- `Alt+H` — Show progressive hint
- **Unlock All** (top right) — Skip linear gating and jump to any lesson or Chapter Test

## Current Curriculum

1. **Chapter 1: Tensors & Creation (`ch1_tensors`)**
   - `01_hello_tensor.py` — Creating tensors with `torch.tensor`
   - `02_zeros_ones_full.py` — Factory functions (`zeros`, `ones`, `full`)
   - `03_ranges_and_dtypes.py` — `torch.arange` and `dtype` (`float32`, `int64`, `bool`)
   - `test_ch1_batch_setup.py` — **Chapter 1 Test:** Transformer token batch & boolean attention mask initialization
2. **Chapter 2: Shapes & Reshaping (`ch2_shapes`)**
   - `01_view_and_reshape.py` — `.view()` / `.reshape()` and `-1` inference
   - `02_squeeze_unsqueeze.py` — Adding/removing singleton dimensions
   - `03_slicing_and_transpose.py` — Tensor slicing and `.transpose()`
   - `test_ch2_multihead_layout.py` — **Chapter 2 Test:** Reshaping `(B, T, C)` into multi-head `(B, H, T, D)`
3. **Chapter 3: Math & Softmax (`ch3_math`)**
   - `01_matmul_and_broadcasting.py` — `@` matrix multiplication and scalar broadcasting
   - `02_reductions_dim.py` — `.sum()` / `.mean()` with `dim` and `keepdim=True`
   - `03_softmax_and_masked_fill.py` — Masking with `float('-inf')` and `F.softmax`
   - `test_ch3_masked_similarity.py` — **Chapter 3 Test:** Masked dot-product similarity scoring
4. **Chapter 4: Masked Attention (`ch4_attention`)**
   - `01_causal_mask_tril.py` — Lower-triangular causal masks with `torch.tril`
   - `02_scaled_qk_scores.py` — Scaled `Q @ K.transpose(-2, -1) / math.sqrt(d_k)`
   - `test_ch4_causal_attention.py` — **Final Test:** End-to-end Causal Masked Self-Attention
