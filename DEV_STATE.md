# Development State & LLM Handoff

Use this file to resume development or onboard a new LLM session without needing the original chat history.

## Architecture Overview

All scripts use classic `<script>` tags (no ES module imports) so the app works directly over `file://`.

- `index.html` — VS Code-style IDE layout (Explorer, Editor, Terminal, Brief, Tensor Inspector, Status Bar).
- `css/styles.css` — Dark+ theme, syntax token styles, inline `.code-blank` inputs, `.tensor-grid` visualizer.
- `js/torch-sim.js` — Custom Python tokenizer/parser + `Tensor` runtime (`window.TorchSim`). Validates answers by executing both user code and `expectedCode`, then comparing resulting tensor shapes, dtypes, and values (`TorchSim.tensorsEqual`).
- `js/curriculum.js` — `window.PYTORCH_CURRICULUM` array of chapters and lessons.
- `js/app.js` — IDE controller, syntax highlighter, `localStorage` persistence (`pytorch_ide_quest_v1`), terminal output, and Tensor Inspector rendering.

## Design Rules to Preserve

1. **No Spoiler Placeholders:** Blank `placeholder` strings must stay generic (`method`, `func`, `attr`, `value`, `axis`, `op`, `F.???`). Never put the answer in the placeholder.
2. **No Spoiler Briefs:** Examples in `briefHtml` must use different variable names, shapes, values, and dimensions from the puzzle being asked. Chapter Test briefs should describe *what* to compute conceptually without spelling out exact Python tokens.
3. **Semantic Validation:** Prefer executing code in `TorchSim` and checking the output tensor rather than strict string matching, so equivalent PyTorch idioms (e.g., `.view` vs `.reshape`) both pass.

## Simulator Capabilities & Current Gaps

- **Supported in `js/torch-sim.js`:** `Tensor` (N-D shapes, `float32`/`int64`/`bool`), broadcasting, `+ - * / // % ** @ == != < <= > >= ~`, slicing/ellipsis, `tensor`, `zeros`, `ones`, `full`, `arange`, `eye`, `tril`, `triu`, `cat`, `stack`, `matmul`, `sqrt`, `F.softmax`, `F.relu`, `F.gelu`, `nn.Linear`, `nn.LayerNorm`, `nn.Embedding`, `nn.ReLU`, `nn.GELU`, `.view`, `.reshape`, `.unsqueeze`, `.squeeze`, `.transpose`, `.permute`, `.sum`, `.mean`, `.masked_fill`, `.T`.
- **Not Yet Implemented (needed for future chapters):**
  - **Autograd & Training Loops:** `.requires_grad`, `.backward()`, `.grad`, `nn.Parameter`, `optim.SGD`/`Adam` (`zero_grad()`, `step()`).
  - **Loss Functions & Regularization:** `nn.CrossEntropyLoss`, `nn.MSELoss`, `nn.Dropout`.
  - **Control Flow in Parser:** `for` loops, `def` / `class` definitions (needed for `nn.Module` and multi-epoch training loops).
  - **Data Utilities:** `Dataset` / `DataLoader` batching simulation.

## Suggested Next Chapters

- **Ch 6: Loss & Backpropagation** — `MSELoss`, `CrossEntropyLoss`, `requires_grad=True`, `.backward()`, `optimizer.step()` (requires adding simple autograd + `for`-loop support to `torch-sim.js`).
- **Ch 7: Full Training Loop** — Combining batching, forward pass, loss, backward, and parameter update on a toy classification/regression task.
- **Ch 8: Vision & Convolutions** — `nn.Conv2d`, `nn.MaxPool2d`, `(B, C, H, W)` image tensors.
