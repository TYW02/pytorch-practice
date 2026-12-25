(function (global) {
  'use strict';

  const CURRICULUM = [
    {
      id: 'ch1_tensors',
      title: 'ch1_tensors',
      label: 'Ch 1: Tensors & Creation',
      lessons: [
        {
          id: 'ch1_01',
          filename: '01_hello_tensor.py',
          title: 'Creating Your First Tensor',
          isTest: false,
          targetVar: 'x',
          checkDtype: false,
          briefHtml: `
            <h3>1.1 Creating a Tensor</h3>
            <p>A <code>torch.Tensor</code> is PyTorch's core multi-dimensional array. You can create one directly from nested Python lists.</p>
            <div class="brief-syntax">t = torch.tensor([[7, 8, 9], [10, 11, 12]])</div>
            <p><strong>Task:</strong> Fill in the blank to create a <code>2x2</code> float tensor <code>x</code> with rows <code>[1.0, 2.0]</code> and <code>[3.0, 4.0]</code>.</p>
          `,
          hints: [
            'Use the torch.tensor(...) constructor.',
            'Pass [[1.0, 2.0], [3.0, 4.0]] inside torch.tensor(...).'
          ],
          template: [
            '# Create a 2x2 tensor from a nested list',
            'x = {{b1}}([[1.0, 2.0], [3.0, 4.0]])',
            'print(x)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'torch.???', solution: 'torch.tensor', width: 130 }
          },
          expectedCode: 'x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])'
        },
        {
          id: 'ch1_02',
          filename: '02_zeros_ones_full.py',
          title: 'Zeros, Ones & Full',
          isTest: false,
          targetVar: 'out',
          checkDtype: false,
          briefHtml: `
            <h3>1.2 Factory Functions</h3>
            <p>Instead of typing every element, PyTorch provides factory functions for common initializations:</p>
            <div class="brief-syntax">torch.zeros(rows, cols)\ntorch.ones(rows, cols)\ntorch.full((rows, cols), value)</div>
            <p><strong>Task:</strong> Create a <code>2x3</code> tensor of zeros <code>a</code>, and a <code>2x3</code> tensor <code>b</code> filled with <code>5.0</code>, then add them together.</p>
          `,
          hints: [
            'Use torch.zeros(2, 3) for the first blank.',
            'Use torch.full((2, 3), 5.0) for the second blank.'
          ],
          template: [
            'a = {{b1}}(2, 3)',
            'b = {{b2}}((2, 3), 5.0)',
            'out = a + b',
            'print(out)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'torch.???', solution: 'torch.zeros', width: 120 },
            b2: { placeholder: 'torch.???', solution: 'torch.full', width: 115 }
          },
          expectedCode: 'a = torch.zeros(2, 3)\nb = torch.full((2, 3), 5.0)\nout = a + b'
        },
        {
          id: 'ch1_03',
          filename: '03_ranges_and_dtypes.py',
          title: 'Ranges & Data Types',
          isTest: false,
          targetVar: 'x',
          checkDtype: true,
          briefHtml: `
            <h3>1.3 Ranges &amp; dtypes</h3>
            <p><code>torch.arange(start, end)</code> generates a 1D sequence (exclusive of <code>end</code>), defaulting to <code>torch.int64</code>.</p>
            <p>You can specify a data type with <code>dtype=torch.float32</code>, <code>dtype=torch.int64</code>, or <code>dtype=torch.bool</code>.</p>
            <div class="brief-syntax">torch.arange(2, 10, dtype=torch.int64)</div>
            <p><strong>Task:</strong> Create a <code>float32</code> tensor containing <code>[0., 1., 2., 3.]</code>.</p>
          `,
          hints: [
            'Use torch.arange(0, 4, ...) or torch.arange(4, ...).',
            'Set dtype=torch.float32.'
          ],
          template: [
            '# Create [0., 1., 2., 3.] with float32 dtype',
            'x = torch.{{b1}}(0, 4, dtype={{b2}})',
            'print(x)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'func', solution: 'arange', width: 85 },
            b2: { placeholder: 'torch.???', solution: 'torch.float32', width: 135 }
          },
          expectedCode: 'x = torch.arange(0, 4, dtype=torch.float32)'
        },
        {
          id: 'ch1_test',
          filename: 'test_ch1_batch_setup.py',
          title: 'Chapter 1 Test: Token Batch & Mask',
          isTest: true,
          targetVar: 'attn_mask',
          checkDtype: true,
          briefHtml: `
            <h3>Chapter 1 Test: Transformer Batch Setup</h3>
            <p><strong>Industry Skill:</strong> Before feeding text into a Transformer, models initialize a <code>token_ids</code> buffer (<code>torch.long</code>) and a boolean <code>attn_mask</code> (<code>torch.bool</code>).</p>
            <p><strong>Task:</strong> Given <code>batch_size = 2</code> and <code>seq_len = 4</code>:</p>
            <p>1. Initialize <code>token_ids</code> with zeros of shape <code>(2, 4)</code> and dtype <code>torch.long</code>.<br>
            2. Initialize <code>attn_mask</code> with ones of shape <code>(2, 4)</code> and dtype <code>torch.bool</code>.</p>
          `,
          hints: [
            'token_ids uses torch.zeros(batch_size, seq_len, dtype=torch.long).',
            'attn_mask uses torch.ones(batch_size, seq_len, dtype=torch.bool).'
          ],
          template: [
            'batch_size = 2',
            'seq_len = 4',
            '',
            'token_ids = {{b1}}(batch_size, seq_len, dtype={{b2}})',
            'attn_mask = {{b3}}(batch_size, seq_len, dtype={{b4}})',
            'print(attn_mask)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'torch.???', solution: 'torch.zeros', width: 120 },
            b2: { placeholder: 'dtype', solution: 'torch.long', width: 115 },
            b3: { placeholder: 'torch.???', solution: 'torch.ones', width: 115 },
            b4: { placeholder: 'dtype', solution: 'torch.bool', width: 115 }
          },
          expectedCode: 'batch_size = 2\nseq_len = 4\ntoken_ids = torch.zeros(batch_size, seq_len, dtype=torch.long)\nattn_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)'
        }
      ]
    },
    {
      id: 'ch2_shapes',
      title: 'ch2_shapes',
      label: 'Ch 2: Shapes & Reshaping',
      lessons: [
        {
          id: 'ch2_01',
          filename: '01_view_and_reshape.py',
          title: 'Reshaping with view & -1',
          isTest: false,
          targetVar: 'grid',
          checkDtype: false,
          briefHtml: `
            <h3>2.1 View &amp; Reshape</h3>
            <p><code>.view(...)</code> and <code>.reshape(...)</code> change a tensor's shape without changing its data. Passing <code>-1</code> lets PyTorch infer that dimension automatically.</p>
            <div class="brief-syntax">a = torch.arange(12)\nm = a.view(3, -1)  # shape (3, 4)</div>
            <p><strong>Task:</strong> Reshape the 8-element vector <code>x</code> into a <code>2x4</code> matrix using <code>-1</code> for the second dimension.</p>
          `,
          hints: [
            'Call x.view(2, -1) or x.reshape(2, -1).',
            'First blank: view, second blank: -1.'
          ],
          template: [
            'x = torch.arange(8)',
            'grid = x.{{b1}}(2, {{b2}})',
            'print(grid)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'method', solution: 'view', width: 90 },
            b2: { placeholder: 'infer', solution: '-1', width: 65 }
          },
          expectedCode: 'x = torch.arange(8)\ngrid = x.view(2, -1)'
        },
        {
          id: 'ch2_02',
          filename: '02_squeeze_unsqueeze.py',
          title: 'Squeeze & Unsqueeze',
          isTest: false,
          targetVar: 'batched',
          checkDtype: false,
          briefHtml: `
            <h3>2.2 Adding &amp; Removing Dimensions</h3>
            <p>Models expect a batch dimension! <code>.unsqueeze(dim)</code> inserts a size-1 dimension at <code>dim</code>, while <code>.squeeze()</code> removes size-1 dimensions.</p>
            <div class="brief-syntax">t = torch.zeros(4)        # shape (4,)\ncol = t.unsqueeze(1)      # shape (4, 1)</div>
            <p><strong>Task:</strong> Turn <code>v</code> of shape <code>(3,)</code> into shape <code>(1, 3)</code>.</p>
          `,
          hints: [
            'Use .unsqueeze(0) to insert a dimension at index 0.'
          ],
          template: [
            'v = torch.tensor([10.0, 20.0, 30.0])',
            'batched = v.{{b1}}({{b2}})',
            'print(batched.shape)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'method', solution: 'unsqueeze', width: 115 },
            b2: { placeholder: 'dim', solution: '0', width: 55 }
          },
          expectedCode: 'v = torch.tensor([10.0, 20.0, 30.0])\nbatched = v.unsqueeze(0)'
        },
        {
          id: 'ch2_03',
          filename: '03_slicing_and_transpose.py',
          title: 'Slicing & Transpose',
          isTest: false,
          targetVar: 'out',
          checkDtype: false,
          briefHtml: `
            <h3>2.3 Slicing &amp; Transpose</h3>
            <p>Slice tensors just like Python lists: <code>x[:, :2]</code> keeps all rows and the first 2 columns. Use <code>.transpose(-2, -1)</code> to swap the last two dimensions.</p>
            <div class="brief-syntax">patch = img[1:, :3]\nswapped = patch.transpose(0, 1)</div>
            <p><strong>Task:</strong> Slice the first 2 columns of <code>x</code> (shape <code>3x3</code> -> <code>3x2</code>), then transpose it to shape <code>2x3</code>.</p>
          `,
          hints: [
            'Slice with [:, :2].',
            'Transpose with .transpose(-2, -1) or .transpose(0, 1).'
          ],
          template: [
            'x = torch.arange(9).view(3, 3)',
            'sub = x[{{b1}}, {{b2}}]',
            'out = sub.{{b3}}(-2, -1)',
            'print(out)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'rows', solution: ':', width: 55 },
            b2: { placeholder: 'cols', solution: ':2', width: 65 },
            b3: { placeholder: 'method', solution: 'transpose', width: 115 }
          },
          expectedCode: 'x = torch.arange(9).view(3, 3)\nsub = x[:, :2]\nout = sub.transpose(-2, -1)'
        },
        {
          id: 'ch2_test',
          filename: 'test_ch2_multihead_layout.py',
          title: 'Chapter 2 Test: Multi-Head Layout',
          isTest: true,
          targetVar: 'heads',
          checkDtype: false,
          briefHtml: `
            <h3>Chapter 2 Test: Multi-Head Attention Reshape</h3>
            <p><strong>Industry Skill:</strong> In Multi-Head Attention, a tensor of shape <code>(B, T, C)</code> is split into <code>H</code> heads of size <code>D</code> (where <code>C = H * D</code>), then transposed to <code>(B, H, T, D)</code> so each head processes sequences in parallel.</p>
            <p><strong>Task:</strong> Given <code>x</code> of shape <code>(1, 2, 4)</code> with <code>B=1, T=2, H=2, D=2</code>:</p>
            <p>1. Reshape <code>x</code> to <code>(1, 2, 2, 2)</code>.<br>
            2. Transpose dims <code>1</code> and <code>2</code> to get <code>(B, H, T, D)</code>.</p>
          `,
          hints: [
            'Use x.view(1, 2, 2, 2) or x.reshape(1, 2, 2, 2).',
            'Swap dims 1 and 2 with .transpose(1, 2).'
          ],
          template: [
            '# x has shape (B=1, T=2, C=4)',
            'x = torch.arange(8, dtype=torch.float32).view(1, 2, 4)',
            '',
            '# Split C=4 into H=2, D=2 and move H before T',
            'split = x.{{b1}}(1, 2, 2, 2)',
            'heads = split.{{b2}}(1, 2)',
            'print(heads.shape)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'method', solution: 'view', width: 110 },
            b2: { placeholder: 'method', solution: 'transpose', width: 115 }
          },
          expectedCode: 'x = torch.arange(8, dtype=torch.float32).view(1, 2, 4)\nsplit = x.view(1, 2, 2, 2)\nheads = split.transpose(1, 2)'
        }
      ]
    },
    {
      id: 'ch3_math',
      title: 'ch3_math',
      label: 'Ch 3: Math & Softmax',
      lessons: [
        {
          id: 'ch3_01',
          filename: '01_matmul_and_broadcasting.py',
          title: 'Matmul & Broadcasting',
          isTest: false,
          targetVar: 'out',
          checkDtype: false,
          briefHtml: `
            <h3>3.1 Matrix Multiplication &amp; Broadcasting</h3>
            <p>Use <code>@</code> (or <code>torch.matmul</code>) for matrix multiplication, and divide by a scalar or smaller tensor using broadcasting.</p>
            <div class="brief-syntax">Y = (W @ X) / 4.0</div>
            <p><strong>Task:</strong> Multiply <code>A</code> <code>(2x3)</code> by <code>B</code> <code>(3x2)</code> and divide by <code>2.0</code>.</p>
          `,
          hints: [
            'Use @ between A and B.',
            'Divide by 2.0.'
          ],
          template: [
            'A = torch.ones(2, 3)',
            'B = torch.full((3, 2), 2.0)',
            'out = (A {{b1}} B) / {{b2}}',
            'print(out)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'op', solution: '@', width: 60 },
            b2: { placeholder: 'scale', solution: '2.0', width: 70 }
          },
          expectedCode: 'A = torch.ones(2, 3)\nB = torch.full((3, 2), 2.0)\nout = (A @ B) / 2.0'
        },
        {
          id: 'ch3_02',
          filename: '02_reductions_dim.py',
          title: 'Reductions along dim',
          isTest: false,
          targetVar: 'centered',
          checkDtype: false,
          briefHtml: `
            <h3>3.2 Reductions with dim &amp; keepdim</h3>
            <p><code>.mean(dim=-1, keepdim=True)</code> computes the mean along the last axis while keeping the dimension size as <code>1</code> so it broadcasts cleanly.</p>
            <div class="brief-syntax">row_sum = t.sum(dim=0, keepdim=True)\nnormed = t / row_sum</div>
            <p><strong>Task:</strong> Mean-center each row of <code>x</code>.</p>
          `,
          hints: [
            'Use mean(dim=-1, keepdim=True).',
            'Subtract mu from x.'
          ],
          template: [
            'x = torch.tensor([[1.0, 3.0], [2.0, 6.0]])',
            'mu = x.{{b1}}(dim=-1, keepdim={{b2}})',
            'centered = x - mu',
            'print(centered)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'method', solution: 'mean', width: 85 },
            b2: { placeholder: 'bool', solution: 'True', width: 75 }
          },
          expectedCode: 'x = torch.tensor([[1.0, 3.0], [2.0, 6.0]])\nmu = x.mean(dim=-1, keepdim=True)\ncentered = x - mu'
        },
        {
          id: 'ch3_03',
          filename: '03_softmax_and_masked_fill.py',
          title: 'masked_fill & Softmax',
          isTest: false,
          targetVar: 'probs',
          checkDtype: false,
          briefHtml: `
            <h3>3.3 Masking with -inf &amp; Softmax</h3>
            <p>To zero out probabilities for masked positions, fill them with <code>float('-inf')</code> before calling <code>F.softmax(scores, dim=-1)</code>.</p>
            <div class="brief-syntax">logits = logits.masked_fill(ignore_idx, -1e9)\ndist = F.softmax(logits, dim=0)</div>
            <p><strong>Task:</strong> Mask out positions where <code>mask == 0</code> and apply softmax along the last dimension.</p>
          `,
          hints: [
            'First blank: masked_fill, second blank: float(\'-inf\').',
            'Third blank: F.softmax, fourth blank: -1.'
          ],
          template: [
            'scores = torch.tensor([[2.0, 2.0, 9.0]])',
            'mask = torch.tensor([[1, 1, 0]])',
            'scores = scores.{{b1}}(mask == 0, {{b2}})',
            'probs = {{b3}}(scores, dim={{b4}})',
            'print(probs)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'method', solution: 'masked_fill', width: 120 },
            b2: { placeholder: 'value', solution: "float('-inf')", width: 125 },
            b3: { placeholder: 'F.???', solution: 'F.softmax', width: 115 },
            b4: { placeholder: 'axis', solution: '-1', width: 55 }
          },
          expectedCode: "scores = torch.tensor([[2.0, 2.0, 9.0]])\nmask = torch.tensor([[1, 1, 0]])\nscores = scores.masked_fill(mask == 0, float('-inf'))\nprobs = F.softmax(scores, dim=-1)"
        },
        {
          id: 'ch3_test',
          filename: 'test_ch3_masked_similarity.py',
          title: 'Chapter 3 Test: Masked Similarity',
          isTest: true,
          targetVar: 'probs',
          checkDtype: false,
          briefHtml: `
            <h3>Chapter 3 Test: Masked Similarity Scoring</h3>
            <p><strong>Industry Skill:</strong> Retrieval &amp; cross-attention layers compute dot-product similarity between queries and keys, mask invalid tokens, and normalize into probabilities.</p>
            <p><strong>Task:</strong> Given <code>queries</code> <code>(2, 2)</code>, <code>keys</code> <code>(2, 2)</code>, and <code>pad_mask</code> <code>(2, 2)</code>:</p>
            <p>1. Compute dot-product similarity <code>scores</code> between <code>queries</code> and transposed <code>keys</code>.<br>
            2. Mask out padded positions (where <code>pad_mask == 0</code>) using negative infinity.<br>
            3. Normalize each row into probabilities along the last dimension.</p>
          `,
          hints: [
            'Use keys.T or keys.transpose(-2, -1).',
            'Mask with scores.masked_fill(pad_mask == 0, float(\'-inf\')).',
            'Normalize with F.softmax(scores, dim=-1).'
          ],
          template: [
            'queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])',
            'keys = torch.tensor([[2.0, 1.0], [1.0, 3.0]])',
            'pad_mask = torch.tensor([[1, 0], [1, 1]])',
            '',
            'scores = queries @ keys.{{b1}}',
            'scores = scores.{{b2}}(pad_mask == 0, {{b3}})',
            'probs = F.softmax(scores, dim={{b4}})',
            'print(probs)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'attr', solution: 'T', width: 55 },
            b2: { placeholder: 'method', solution: 'masked_fill', width: 120 },
            b3: { placeholder: 'value', solution: "float('-inf')", width: 125 },
            b4: { placeholder: 'axis', solution: '-1', width: 55 }
          },
          expectedCode: "queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])\nkeys = torch.tensor([[2.0, 1.0], [1.0, 3.0]])\npad_mask = torch.tensor([[1, 0], [1, 1]])\nscores = queries @ keys.T\nscores = scores.masked_fill(pad_mask == 0, float('-inf'))\nprobs = F.softmax(scores, dim=-1)"
        }
      ]
    },
    {
      id: 'ch4_attention',
      title: 'ch4_attention',
      label: 'Ch 4: Masked Attention',
      lessons: [
        {
          id: 'ch4_01',
          filename: '01_causal_mask_tril.py',
          title: 'Causal Mask with tril',
          isTest: false,
          targetVar: 'mask',
          checkDtype: false,
          briefHtml: `
            <h3>4.1 Lower-Triangular Causal Mask</h3>
            <p>In autoregressive LLMs (like GPT), token <code>i</code> can only attend to tokens <code>&le; i</code>. <code>torch.tril(...)</code> zeroes out everything above the main diagonal.</p>
            <div class="brief-syntax">lower = torch.tril(torch.full((3, 3), 7))</div>
            <p><strong>Task:</strong> Create a <code>4x4</code> lower-triangular causal mask of ones and zeros.</p>
          `,
          hints: [
            'Wrap torch.ones(4, 4) inside torch.tril(...).'
          ],
          template: [
            'T = 4',
            'mask = torch.{{b1}}(torch.{{b2}}(T, T))',
            'print(mask)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'func', solution: 'tril', width: 75 },
            b2: { placeholder: 'func', solution: 'ones', width: 80 }
          },
          expectedCode: 'T = 4\nmask = torch.tril(torch.ones(T, T))'
        },
        {
          id: 'ch4_02',
          filename: '02_scaled_qk_scores.py',
          title: 'Scaled QK Dot-Product',
          isTest: false,
          targetVar: 'scores',
          checkDtype: false,
          briefHtml: `
            <h3>4.2 Scaled QK<sup>T</sup> Scores</h3>
            <p>Attention scores are computed by multiplying <code>Q</code> <code>(B, T, d_k)</code> by <code>K</code> transposed on its last two dims <code>(B, d_k, T)</code>, then dividing by <code>math.sqrt(d_k)</code> to keep gradients stable.</p>
            <div class="brief-syntax">sim = (A @ B.transpose(0, 1)) / math.sqrt(dim)</div>
            <p><strong>Task:</strong> Compute the scaled dot-product attention scores.</p>
          `,
          hints: [
            'Transpose K with K.transpose(-2, -1).',
            'Scale by dividing by math.sqrt(d_k).'
          ],
          template: [
            'd_k = 4',
            'Q = torch.ones(1, 3, d_k)',
            'K = torch.ones(1, 3, d_k)',
            'scores = (Q @ K.{{b1}}(-2, -1)) / math.{{b2}}(d_k)',
            'print(scores)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'method', solution: 'transpose', width: 115 },
            b2: { placeholder: 'func', solution: 'sqrt', width: 75 }
          },
          expectedCode: 'd_k = 4\nQ = torch.ones(1, 3, d_k)\nK = torch.ones(1, 3, d_k)\nscores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)'
        },
        {
          id: 'ch4_test',
          filename: 'test_ch4_causal_attention.py',
          title: 'Final Test: Causal Self-Attention',
          isTest: true,
          targetVar: 'out',
          checkDtype: false,
          briefHtml: `
            <h3>Final Chapter Test: Causal Masked Self-Attention</h3>
            <p><strong>Industry Skill:</strong> Implement the core Transformer decoder attention equation from scratch:</p>
            <div class="brief-syntax">Attn(Q, K, V) = softmax(mask(QK^T / sqrt(d_k))) V</div>
            <p><strong>Task:</strong> Combine everything you learned across Chapters 1–4:</p>
            <p>1. Compute scaled dot-product <code>scores</code> between <code>Q</code> and transposed <code>K</code>, divided by the square root of <code>d_k</code>.<br>
            2. Build a <code>4x4</code> lower-triangular causal mask.<br>
            3. Mask future tokens (where <code>mask == 0</code>) with negative infinity.<br>
            4. Convert scores to attention weights along the last dimension and multiply by <code>V</code>.</p>
          `,
          hints: [
            'Line 1: K.transpose(-2, -1) and math.sqrt(d_k).',
            'Line 2: torch.tril(torch.ones(T, T)).',
            'Line 3: scores.masked_fill(mask == 0, float(\'-inf\')).',
            'Line 4: F.softmax(scores, dim=-1) and weights @ V.'
          ],
          template: [
            'T = 4',
            'd_k = 4',
            'Q = torch.tensor([[[1., 0., 0., 0.], [0., 1., 0., 0.], [1., 1., 0., 0.], [0., 0., 1., 0.]]])',
            'K = torch.tensor([[[1., 0., 0., 0.], [0., 2., 0., 0.], [1., 1., 0., 0.], [0., 0., 2., 0.]]])',
            'V = torch.tensor([[[1., 0., 0., 0.], [0., 2., 0., 0.], [0., 0., 3., 0.], [0., 0., 0., 4.]]])',
            '',
            'scores = (Q @ K.{{b1}}(-2, -1)) / math.{{b2}}(d_k)',
            'mask = torch.{{b3}}(torch.ones(T, T))',
            'scores = scores.{{b4}}(mask == 0, {{b5}})',
            'weights = {{b6}}(scores, dim=-1)',
            'out = weights {{b7}} V',
            'print(out)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'method', solution: 'transpose', width: 115 },
            b2: { placeholder: 'func', solution: 'sqrt', width: 70 },
            b3: { placeholder: 'func', solution: 'tril', width: 70 },
            b4: { placeholder: 'method', solution: 'masked_fill', width: 120 },
            b5: { placeholder: 'value', solution: "float('-inf')", width: 125 },
            b6: { placeholder: 'F.???', solution: 'F.softmax', width: 110 },
            b7: { placeholder: 'op', solution: '@', width: 55 }
          },
          expectedCode: "T = 4\nd_k = 4\nQ = torch.tensor([[[1., 0., 0., 0.], [0., 1., 0., 0.], [1., 1., 0., 0.], [0., 0., 1., 0.]]])\nK = torch.tensor([[[1., 0., 0., 0.], [0., 2., 0., 0.], [1., 1., 0., 0.], [0., 0., 2., 0.]]])\nV = torch.tensor([[[1., 0., 0., 0.], [0., 2., 0., 0.], [0., 0., 3., 0.], [0., 0., 0., 4.]]])\nscores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)\nmask = torch.tril(torch.ones(T, T))\nscores = scores.masked_fill(mask == 0, float('-inf'))\nweights = F.softmax(scores, dim=-1)\nout = weights @ V"
        }
      ]
    },
    {
      id: 'ch5_transformer',
      title: 'ch5_transformer',
      label: 'Ch 5: Neural Nets & Transformer Block',
      lessons: [
        {
          id: 'ch5_01',
          filename: '01_embedding_and_linear.py',
          title: 'Embedding & Linear Layers',
          isTest: false,
          targetVar: 'out',
          checkDtype: false,
          briefHtml: `
            <h3>5.1 Embeddings &amp; Linear Projections</h3>
            <p><code>nn.Embedding(vocab_size, d_model)</code> maps integer token IDs to dense vectors. <code>nn.Linear(in_features, out_features)</code> applies a learned linear transformation <code>xW<sup>T</sup> + b</code>.</p>
            <div class="brief-syntax">lookup = nn.Embedding(50, 16)\nproj = nn.Linear(16, 32)\ny = proj(lookup(ids))</div>
            <p><strong>Task:</strong> Embed <code>tokens</code> using a vocab size of <code>10</code> and embedding dim <code>4</code>, then project from <code>4</code> to <code>8</code> features.</p>
          `,
          hints: [
            'Create the embedding layer with nn.Embedding(10, 4).',
            'Create the projection layer with nn.Linear(4, 8), then pass emb into proj(...).'
          ],
          template: [
            'tokens = torch.tensor([[1, 3, 2]])',
            'embed = nn.{{b1}}(10, 4)',
            'proj = nn.{{b2}}(4, 8)',
            '',
            'emb = embed(tokens)',
            'out = {{b3}}(emb)',
            'print(out.shape)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'layer', solution: 'Embedding', width: 110 },
            b2: { placeholder: 'layer', solution: 'Linear', width: 95 },
            b3: { placeholder: 'var', solution: 'proj', width: 75 }
          },
          expectedCode: 'tokens = torch.tensor([[1, 3, 2]])\nembed = nn.Embedding(10, 4)\nproj = nn.Linear(4, 8)\nemb = embed(tokens)\nout = proj(emb)'
        },
        {
          id: 'ch5_02',
          filename: '02_activations_and_layernorm.py',
          title: 'LayerNorm & GELU Activation',
          isTest: false,
          targetVar: 'out',
          checkDtype: false,
          briefHtml: `
            <h3>5.2 Normalization &amp; Activations</h3>
            <p><code>nn.LayerNorm(d_model)</code> normalizes each token vector to zero mean and unit variance across its feature dimension. Non-linear activations like <code>F.gelu(x)</code> or <code>F.relu(x)</code> let networks learn complex functions.</p>
            <div class="brief-syntax">ln = nn.LayerNorm(16)\ny = F.relu(ln(hidden))</div>
            <p><strong>Task:</strong> Normalize <code>x</code> (feature size <code>4</code>) with LayerNorm, then apply the <code>GELU</code> activation function.</p>
          `,
          hints: [
            'Initialize norm = nn.LayerNorm(4).',
            'Apply F.gelu(norm(x)).'
          ],
          template: [
            'x = torch.tensor([[1.0, -2.0, 3.0, 0.5]])',
            'norm = nn.{{b1}}(4)',
            'h = norm(x)',
            'out = {{b2}}(h)',
            'print(out)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'layer', solution: 'LayerNorm', width: 115 },
            b2: { placeholder: 'F.???', solution: 'F.gelu', width: 95 }
          },
          expectedCode: 'x = torch.tensor([[1.0, -2.0, 3.0, 0.5]])\nnorm = nn.LayerNorm(4)\nh = norm(x)\nout = F.gelu(h)'
        },
        {
          id: 'ch5_03',
          filename: '03_residual_mlp.py',
          title: 'Pre-Norm Residual MLP',
          isTest: false,
          targetVar: 'out',
          checkDtype: false,
          briefHtml: `
            <h3>5.3 Residual Connections &amp; Feed-Forward MLP</h3>
            <p>Modern Transformers use <strong>Pre-Norm residual connections</strong>: normalize the input first, run the sublayer, and add the original input back so gradients flow cleanly.</p>
            <div class="brief-syntax">h = z + sublayer(ln(z))</div>
            <p><strong>Task:</strong> Complete the Pre-Norm MLP block: normalize <code>x</code>, expand with <code>fc1</code>, apply <code>F.gelu</code>, project back with <code>fc2</code>, and add the residual <code>x</code>.</p>
          `,
          hints: [
            'First normalize x with norm(x).',
            'Pass fc1(...) through F.gelu(...).',
            'Add the residual x + fc2(...).'
          ],
          template: [
            'x = torch.tensor([[[1.0, 0.5, -1.0, 2.0]]])',
            'norm = nn.LayerNorm(4)',
            'fc1 = nn.Linear(4, 16)',
            'fc2 = nn.Linear(16, 4)',
            '',
            'h = fc1({{b1}}(x))',
            'h = {{b2}}(h)',
            'out = {{b3}} + fc2(h)',
            'print(out)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'var', solution: 'norm', width: 80 },
            b2: { placeholder: 'F.???', solution: 'F.gelu', width: 95 },
            b3: { placeholder: 'residual', solution: 'x', width: 65 }
          },
          expectedCode: 'x = torch.tensor([[[1.0, 0.5, -1.0, 2.0]]])\nnorm = nn.LayerNorm(4)\nfc1 = nn.Linear(4, 16)\nfc2 = nn.Linear(16, 4)\nh = fc1(norm(x))\nh = F.gelu(h)\nout = x + fc2(h)'
        },
        {
          id: 'ch5_test',
          filename: 'test_ch5_transformer_block.py',
          title: 'Chapter 5 Test: Pre-Norm Transformer Block',
          isTest: true,
          targetVar: 'out',
          checkDtype: false,
          briefHtml: `
            <h3>Chapter 5 Test: Pre-Norm Transformer Block</h3>
            <p><strong>Industry Skill:</strong> Assemble a complete GPT-style Pre-Norm Transformer Decoder Block combining Chapters 1–5:</p>
            <p>1. Normalize <code>x</code> with <code>norm1</code> and project to <code>Q</code>, <code>K</code>, <code>V</code>.<br>
            2. Compute causal masked self-attention (scaled dot-product, lower-triangular mask, negative infinity fill, softmax along last axis) and project with <code>o_proj</code>.<br>
            3. Add the first residual connection back to <code>x</code>.<br>
            4. Normalize with <code>norm2</code>, run the GELU MLP (<code>fc1</code> → activation → <code>fc2</code>), and add the second residual.</p>
          `,
          hints: [
            'Normalize x with norm1(x) before projecting Q, K, V.',
            'Attention: K.transpose(-2, -1) / math.sqrt(d_k), torch.tril(torch.ones(T, T)), masked_fill(mask == 0, float(\'-inf\')), F.softmax(scores, dim=-1).',
            'First residual: x = x + o_proj(weights @ V).',
            'MLP residual: out = x + fc2(F.gelu(fc1(norm2(x)))).'
          ],
          template: [
            'T = 3',
            'd_k = 4',
            'x = torch.tensor([[[1.0, 0.0, -1.0, 0.5], [0.5, 1.0, 0.0, -0.5], [-0.5, 0.5, 1.0, 0.0]]])',
            'norm1 = nn.LayerNorm(d_k)',
            'norm2 = nn.LayerNorm(d_k)',
            'q_proj = nn.Linear(d_k, d_k)',
            'k_proj = nn.Linear(d_k, d_k)',
            'v_proj = nn.Linear(d_k, d_k)',
            'o_proj = nn.Linear(d_k, d_k)',
            'fc1 = nn.Linear(d_k, 16)',
            'fc2 = nn.Linear(16, d_k)',
            '',
            'h = {{b1}}(x)',
            'Q = q_proj(h)',
            'K = k_proj(h)',
            'V = v_proj(h)',
            '',
            'scores = (Q @ K.{{b2}}(-2, -1)) / math.sqrt(d_k)',
            'mask = torch.{{b3}}(torch.ones(T, T))',
            'scores = scores.{{b4}}(mask == 0, {{b5}})',
            'weights = {{b6}}(scores, dim=-1)',
            'x = x + o_proj(weights @ V)',
            '',
            'out = x + fc2({{b7}}(fc1(norm2(x))))',
            'print(out)'
          ].join('\n'),
          blanks: {
            b1: { placeholder: 'layer', solution: 'norm1', width: 80 },
            b2: { placeholder: 'method', solution: 'transpose', width: 115 },
            b3: { placeholder: 'func', solution: 'tril', width: 70 },
            b4: { placeholder: 'method', solution: 'masked_fill', width: 120 },
            b5: { placeholder: 'value', solution: "float('-inf')", width: 125 },
            b6: { placeholder: 'F.???', solution: 'F.softmax', width: 110 },
            b7: { placeholder: 'F.???', solution: 'F.gelu', width: 95 }
          },
          expectedCode: "T = 3\nd_k = 4\nx = torch.tensor([[[1.0, 0.0, -1.0, 0.5], [0.5, 1.0, 0.0, -0.5], [-0.5, 0.5, 1.0, 0.0]]])\nnorm1 = nn.LayerNorm(d_k)\nnorm2 = nn.LayerNorm(d_k)\nq_proj = nn.Linear(d_k, d_k)\nk_proj = nn.Linear(d_k, d_k)\nv_proj = nn.Linear(d_k, d_k)\no_proj = nn.Linear(d_k, d_k)\nfc1 = nn.Linear(d_k, 16)\nfc2 = nn.Linear(16, d_k)\nh = norm1(x)\nQ = q_proj(h)\nK = k_proj(h)\nV = v_proj(h)\nscores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)\nmask = torch.tril(torch.ones(T, T))\nscores = scores.masked_fill(mask == 0, float('-inf'))\nweights = F.softmax(scores, dim=-1)\nx = x + o_proj(weights @ V)\nout = x + fc2(F.gelu(fc1(norm2(x))))"
        }
      ]
    }
  ];

  global.PYTORCH_CURRICULUM = CURRICULUM;
})(window);
