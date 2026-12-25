(function (global) {
  'use strict';

  const DTYPE_FLOAT32 = 'torch.float32';
  const DTYPE_INT64 = 'torch.int64';
  const DTYPE_BOOL = 'torch.bool';

  class TorchError extends Error {
    constructor(type, message) {
      super(message);
      this.errorType = type;
    }
  }

  function normalizeDtype(dt) {
    if (!dt) return null;
    if (dt === DTYPE_FLOAT32 || dt === 'float32' || dt === 'float') return DTYPE_FLOAT32;
    if (dt === DTYPE_INT64 || dt === 'int64' || dt === 'long' || dt === 'int') return DTYPE_INT64;
    if (dt === DTYPE_BOOL || dt === 'bool') return DTYPE_BOOL;
    throw new TorchError('TypeError', `Invalid dtype: ${dt}`);
  }

  function computeStrides(shape) {
    const strides = new Array(shape.length);
    let acc = 1;
    for (let i = shape.length - 1; i >= 0; i--) {
      strides[i] = acc;
      acc *= shape[i];
    }
    return strides;
  }

  function numelOf(shape) {
    return shape.reduce((a, b) => a * b, 1);
  }

  function broadcastShapes(s1, s2) {
    const len = Math.max(s1.length, s2.length);
    const out = new Array(len);
    for (let i = 0; i < len; i++) {
      const d1 = i < len - s1.length ? 1 : s1[i - (len - s1.length)];
      const d2 = i < len - s2.length ? 1 : s2[i - (len - s2.length)];
      if (d1 !== d2 && d1 !== 1 && d2 !== 1) {
        throw new TorchError(
          'RuntimeError',
          `The size of tensor a (${d1}) must match the size of tensor b (${d2}) at non-singleton dimension ${i}`
        );
      }
      out[i] = Math.max(d1, d2);
    }
    return out;
  }

  function inferNestedShape(arr) {
    if (!Array.isArray(arr)) return [];
    if (arr.length === 0) return [0];
    const firstShape = inferNestedShape(arr[0]);
    for (let i = 1; i < arr.length; i++) {
      const s = inferNestedShape(arr[i]);
      if (s.length !== firstShape.length || s.some((v, idx) => v !== firstShape[idx])) {
        throw new TorchError('ValueError', 'expected sequence of length ' + firstShape[0] + ' at dim 1');
      }
    }
    return [arr.length, ...firstShape];
  }

  function flattenNested(arr, out) {
    if (!Array.isArray(arr)) {
      out.push(arr);
      return;
    }
    for (let i = 0; i < arr.length; i++) {
      flattenNested(arr[i], out);
    }
  }

  function inferDtypeFromFlat(flat) {
    let hasFloat = false;
    let allBool = flat.length > 0;
    for (const v of flat) {
      if (typeof v !== 'boolean') allBool = false;
      if (typeof v === 'number' && !Number.isInteger(v)) hasFloat = true;
    }
    if (allBool) return DTYPE_BOOL;
    return hasFloat ? DTYPE_FLOAT32 : DTYPE_INT64;
  }

  function castVal(v, dtype) {
    if (dtype === DTYPE_BOOL) return v ? 1 : 0;
    if (dtype === DTYPE_INT64) return Math.trunc(Number(v));
    return Number(v);
  }

  function normalizeDim(dim, ndim) {
    let d = dim < 0 ? ndim + dim : dim;
    if (d < 0 || d >= ndim) {
      throw new TorchError(
        'IndexError',
        `Dimension out of range (expected to be in range of [-${ndim}, ${ndim - 1}], but got ${dim})`
      );
    }
    return d;
  }

  function coordsFromFlat(idx, strides, shape) {
    const coords = new Array(shape.length);
    let rem = idx;
    for (let i = 0; i < shape.length; i++) {
      coords[i] = Math.floor(rem / strides[i]);
      rem %= strides[i];
    }
    return coords;
  }

  function flatFromCoords(coords, strides) {
    let idx = 0;
    for (let i = 0; i < coords.length; i++) {
      idx += coords[i] * strides[i];
    }
    return idx;
  }

  function formatNumber(v, dtype) {
    if (dtype === DTYPE_BOOL) return v ? 'True' : 'False';
    if (dtype === DTYPE_INT64) return String(Math.trunc(v));
    if (v === Infinity) return 'inf';
    if (v === -Infinity) return '-inf';
    if (Number.isNaN(v)) return 'nan';
    if (Object.is(v, -0)) v = 0;
    if (Number.isInteger(v)) return v.toFixed(1) === String(v) + '.0' ? String(v) + '.' : String(v) + '.';
    const rounded = Number(v.toFixed(4));
    return String(rounded);
  }

  class Size extends Array {
    toString() {
      return `torch.Size([${this.join(', ')}])`;
    }
  }

  class Tensor {
    constructor(data, shape, dtype = DTYPE_FLOAT32) {
      this.shape = new Size(...shape);
      this.dtype = normalizeDtype(dtype) || DTYPE_FLOAT32;
      this.data = data.map((v) => castVal(v, this.dtype));
    }

    get ndim() {
      return this.shape.length;
    }

    get T() {
      if (this.ndim !== 2) {
        throw new TorchError('RuntimeError', `tensor.T expects a 2D tensor, but got ${this.ndim}D`);
      }
      return this.transpose(0, 1);
    }

    numel() {
      return this.data.length;
    }

    size(dim) {
      if (dim === undefined) return this.shape;
      const d = normalizeDim(dim, this.ndim);
      return this.shape[d];
    }

    clone() {
      return new Tensor([...this.data], [...this.shape], this.dtype);
    }

    to(dtype) {
      const dt = normalizeDtype(dtype);
      return new Tensor(this.data, [...this.shape], dt);
    }

    float() { return this.to(DTYPE_FLOAT32); }
    long() { return this.to(DTYPE_INT64); }
    int() { return this.to(DTYPE_INT64); }
    bool() { return this.to(DTYPE_BOOL); }

    item() {
      if (this.data.length !== 1) {
        throw new TorchError('RuntimeError', 'a Tensor with ' + this.data.length + ' elements cannot be converted to Scalar');
      }
      return this.dtype === DTYPE_BOOL ? Boolean(this.data[0]) : this.data[0];
    }

    tolist() {
      if (this.ndim === 0) return this.item();
      const build = (offset, dim) => {
        const len = this.shape[dim];
        if (dim === this.ndim - 1) {
          const res = [];
          for (let i = 0; i < len; i++) {
            const v = this.data[offset + i];
            res.push(this.dtype === DTYPE_BOOL ? Boolean(v) : v);
          }
          return res;
        }
        const stride = numelOf(this.shape.slice(dim + 1));
        const res = [];
        for (let i = 0; i < len; i++) {
          res.push(build(offset + i * stride, dim + 1));
        }
        return res;
      };
      return build(0, 0);
    }

    view(...args) {
      const dims = args.length === 1 && Array.isArray(args[0]) ? args[0] : args;
      const total = this.numel();
      let inferIdx = -1;
      let knownProd = 1;
      const newShape = dims.map((d, i) => {
        if (d === -1) {
          if (inferIdx !== -1) throw new TorchError('RuntimeError', 'only one dimension can be inferred');
          inferIdx = i;
          return -1;
        }
        knownProd *= d;
        return d;
      });
      if (inferIdx !== -1) {
        if (total % knownProd !== 0) {
          throw new TorchError('RuntimeError', `shape '[${dims.join(', ')}]' is invalid for input of size ${total}`);
        }
        newShape[inferIdx] = total / knownProd;
      } else if (knownProd !== total) {
        throw new TorchError('RuntimeError', `shape '[${dims.join(', ')}]' is invalid for input of size ${total}`);
      }
      return new Tensor([...this.data], newShape, this.dtype);
    }

    reshape(...args) {
      return this.view(...args);
    }

    unsqueeze(dim) {
      const ndim = this.ndim + 1;
      const d = normalizeDim(dim, ndim);
      const newShape = [...this.shape];
      newShape.splice(d, 0, 1);
      return new Tensor([...this.data], newShape, this.dtype);
    }

    squeeze(dim) {
      if (dim === undefined) {
        const newShape = this.shape.filter((s) => s !== 1);
        return new Tensor([...this.data], newShape, this.dtype);
      }
      const d = normalizeDim(dim, this.ndim);
      if (this.shape[d] !== 1) return this.clone();
      const newShape = [...this.shape];
      newShape.splice(d, 1);
      return new Tensor([...this.data], newShape, this.dtype);
    }

    permute(...args) {
      const dims = args.length === 1 && Array.isArray(args[0]) ? args[0] : args;
      if (dims.length !== this.ndim) {
        throw new TorchError('RuntimeError', `permute(sparse_coo): number of dimensions in the tensor input (${this.ndim}) does not match the length of the desired ordering of dimensions (${dims.length})`);
      }
      const normDims = dims.map((d) => normalizeDim(d, this.ndim));
      const newShape = normDims.map((d) => this.shape[d]);
      const oldStrides = computeStrides(this.shape);
      const newStrides = computeStrides(newShape);
      const newData = new Array(this.numel());
      for (let i = 0; i < this.numel(); i++) {
        const newCoords = coordsFromFlat(i, newStrides, newShape);
        const oldCoords = new Array(this.ndim);
        for (let j = 0; j < this.ndim; j++) {
          oldCoords[normDims[j]] = newCoords[j];
        }
        newData[i] = this.data[flatFromCoords(oldCoords, oldStrides)];
      }
      return new Tensor(newData, newShape, this.dtype);
    }

    transpose(dim0, dim1) {
      const d0 = normalizeDim(dim0, this.ndim);
      const d1 = normalizeDim(dim1, this.ndim);
      const order = Array.from({ length: this.ndim }, (_, i) => i);
      [order[d0], order[d1]] = [order[d1], order[d0]];
      return this.permute(order);
    }

    tril(diagonal = 0) {
      if (this.ndim < 2) throw new TorchError('RuntimeError', 'tril requires at least 2 dimensions');
      const rows = this.shape[this.ndim - 2];
      const cols = this.shape[this.ndim - 1];
      const matSize = rows * cols;
      const out = [...this.data];
      for (let base = 0; base < out.length; base += matSize) {
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            if (c > r + diagonal) out[base + r * cols + c] = 0;
          }
        }
      }
      return new Tensor(out, [...this.shape], this.dtype);
    }

    triu(diagonal = 0) {
      if (this.ndim < 2) throw new TorchError('RuntimeError', 'triu requires at least 2 dimensions');
      const rows = this.shape[this.ndim - 2];
      const cols = this.shape[this.ndim - 1];
      const matSize = rows * cols;
      const out = [...this.data];
      for (let base = 0; base < out.length; base += matSize) {
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            if (c < r + diagonal) out[base + r * cols + c] = 0;
          }
        }
      }
      return new Tensor(out, [...this.shape], this.dtype);
    }

    masked_fill(mask, value) {
      const maskTensor = mask instanceof Tensor ? mask : torch.tensor(mask, { dtype: DTYPE_BOOL });
      const outShape = broadcastShapes(this.shape, maskTensor.shape);
      if (outShape.some((v, i) => v !== this.shape[i])) {
        throw new TorchError('RuntimeError', `The expanded size of the tensor (${this.shape}) must match the mask (${maskTensor.shape})`);
      }
      const res = elementwiseOp(this, maskTensor, (a, m) => (m ? Number(value) : a), this.dtype);
      return res;
    }

    sum(dim = undefined, keepdim = false) {
      return reduceOp(this, dim, keepdim, (vals) => vals.reduce((a, b) => a + b, 0));
    }

    mean(dim = undefined, keepdim = false) {
      const src = this.dtype === DTYPE_INT64 ? this.float() : this;
      return reduceOp(src, dim, keepdim, (vals) => vals.reduce((a, b) => a + b, 0) / vals.length, DTYPE_FLOAT32);
    }

    softmax(dim) {
      if (dim === undefined) throw new TorchError('TypeError', 'softmax() missing 1 required positional argument: "dim"');
      const d = normalizeDim(dim, this.ndim);
      const src = this.dtype === DTYPE_FLOAT32 ? this : this.float();
      const strides = computeStrides(src.shape);
      const dimLen = src.shape[d];
      const dimStride = strides[d];
      const out = new Array(src.numel());

      for (let i = 0; i < src.numel(); i++) {
        const coords = coordsFromFlat(i, strides, src.shape);
        if (coords[d] !== 0) continue;

        let maxVal = -Infinity;
        for (let k = 0; k < dimLen; k++) {
          const val = src.data[i + k * dimStride];
          if (val > maxVal) maxVal = val;
        }

        let sumExp = 0;
        const exps = new Array(dimLen);
        for (let k = 0; k < dimLen; k++) {
          const val = src.data[i + k * dimStride];
          const e = val === -Infinity ? 0 : Math.exp(val - maxVal);
          exps[k] = e;
          sumExp += e;
        }

        for (let k = 0; k < dimLen; k++) {
          out[i + k * dimStride] = sumExp === 0 ? 0 : exps[k] / sumExp;
        }
      }
      return new Tensor(out, [...src.shape], DTYPE_FLOAT32);
    }

    matmul(other) {
      return torch.matmul(this, other);
    }

    toString() {
      const formatArr = (arr, depth) => {
        if (!Array.isArray(arr)) return formatNumber(arr, this.dtype);
        if (arr.length === 0) return '[]';
        if (!Array.isArray(arr[0])) {
          return '[' + arr.map((v) => formatNumber(v, this.dtype)).join(', ') + ']';
        }
        const pad = ' '.repeat(7 + depth + 1);
        const sep = depth === 0 && arr.length > 1 && Array.isArray(arr[0][0]) ? ',\n\n' + pad : ',\n' + pad;
        return '[' + arr.map((sub) => formatArr(sub, depth + 1)).join(sep) + ']';
      };
      const body = this.ndim === 0 ? formatNumber(this.data[0], this.dtype) : formatArr(this.tolist(), 0);
      const dtypeSuffix = this.dtype === DTYPE_FLOAT32 ? '' : `, dtype=${this.dtype}`;
      return `tensor(${body}${dtypeSuffix})`;
    }
  }

  function reduceOp(tensor, dim, keepdim, fn, forceDtype = null) {
    const outDtype = forceDtype || tensor.dtype;
    if (dim === undefined || dim === null) {
      const val = fn(tensor.data);
      const shape = keepdim ? new Array(tensor.ndim).fill(1) : [];
      return new Tensor([val], shape, outDtype);
    }
    const d = normalizeDim(dim, tensor.ndim);
    const outShape = [...tensor.shape];
    if (keepdim) outShape[d] = 1;
    else outShape.splice(d, 1);

    const inStrides = computeStrides(tensor.shape);
    const dimLen = tensor.shape[d];
    const dimStride = inStrides[d];

    const tempShape = [...tensor.shape];
    tempShape[d] = 1;
    const tempStrides = computeStrides(tempShape);
    const tempNumel = numelOf(tempShape);
    const outData = new Array(tempNumel);

    for (let i = 0; i < tempNumel; i++) {
      const coords = coordsFromFlat(i, tempStrides, tempShape);
      const baseIdx = flatFromCoords(coords, inStrides);
      const sliceVals = new Array(dimLen);
      for (let k = 0; k < dimLen; k++) {
        sliceVals[k] = tensor.data[baseIdx + k * dimStride];
      }
      outData[i] = fn(sliceVals);
    }
    return new Tensor(outData, outShape, outDtype);
  }

  function elementwiseOp(a, b, fn, forceDtype = null) {
    const ta = a instanceof Tensor ? a : new Tensor([a], [], typeof a === 'boolean' ? DTYPE_BOOL : (Number.isInteger(a) ? DTYPE_INT64 : DTYPE_FLOAT32));
    const tb = b instanceof Tensor ? b : new Tensor([b], [], typeof b === 'boolean' ? DTYPE_BOOL : (Number.isInteger(b) ? DTYPE_INT64 : DTYPE_FLOAT32));
    const outShape = broadcastShapes(ta.shape, tb.shape);
    const outStrides = computeStrides(outShape);
    const outNumel = numelOf(outShape);

    const padStrides = (t) => {
      const s = computeStrides(t.shape);
      const padded = new Array(outShape.length).fill(0);
      const offset = outShape.length - t.shape.length;
      for (let i = 0; i < t.shape.length; i++) {
        padded[offset + i] = t.shape[i] === 1 ? 0 : s[i];
      }
      return padded;
    };

    const sa = padStrides(ta);
    const sb = padStrides(tb);
    const outData = new Array(outNumel);

    for (let i = 0; i < outNumel; i++) {
      const coords = coordsFromFlat(i, outStrides, outShape);
      let ia = 0;
      let ib = 0;
      for (let d = 0; d < outShape.length; d++) {
        ia += coords[d] * sa[d];
        ib += coords[d] * sb[d];
      }
      outData[i] = fn(ta.data[ia], tb.data[ib]);
    }

    let outDtype = forceDtype;
    if (!outDtype) {
      if (ta.dtype === DTYPE_FLOAT32 || tb.dtype === DTYPE_FLOAT32) outDtype = DTYPE_FLOAT32;
      else if (ta.dtype === DTYPE_INT64 || tb.dtype === DTYPE_INT64) outDtype = DTYPE_INT64;
      else outDtype = DTYPE_BOOL;
    }
    return new Tensor(outData, outShape, outDtype);
  }

  function sliceTensor(tensor, specs) {
    // specs: array of { kind: 'index', val } | { kind: 'slice', start, stop, step } | { kind: 'ellipsis' }
    const expanded = [];
    let ellipsisSeen = false;
    const nonEllipsisCount = specs.filter((s) => s.kind !== 'ellipsis').length;
    for (const s of specs) {
      if (s.kind === 'ellipsis') {
        if (ellipsisSeen) throw new TorchError('IndexError', 'an index can only have a single ellipsis ("...")');
        ellipsisSeen = true;
        const fill = tensor.ndim - nonEllipsisCount;
        for (let k = 0; k < fill; k++) expanded.push({ kind: 'slice', start: null, stop: null, step: 1 });
      } else {
        expanded.push(s);
      }
    }
    while (expanded.length < tensor.ndim) {
      expanded.push({ kind: 'slice', start: null, stop: null, step: 1 });
    }
    if (expanded.length > tensor.ndim) {
      throw new TorchError('IndexError', `too many indices for tensor of dimension ${tensor.ndim}`);
    }

    const dimIndices = [];
    const outShape = [];
    for (let d = 0; d < tensor.ndim; d++) {
      const len = tensor.shape[d];
      const sp = expanded[d];
      if (sp.kind === 'index') {
        let idx = sp.val < 0 ? len + sp.val : sp.val;
        if (idx < 0 || idx >= len) {
          throw new TorchError('IndexError', `index ${sp.val} is out of bounds for dimension ${d} with size ${len}`);
        }
        dimIndices.push([idx]);
      } else {
        const step = sp.step == null ? 1 : sp.step;
        let start = sp.start == null ? 0 : (sp.start < 0 ? Math.max(0, len + sp.start) : Math.min(len, sp.start));
        let stop = sp.stop == null ? len : (sp.stop < 0 ? Math.max(0, len + sp.stop) : Math.min(len, sp.stop));
        const idxs = [];
        for (let k = start; k < stop; k += step) idxs.push(k);
        dimIndices.push(idxs);
        outShape.push(idxs.length);
      }
    }

    const outData = [];
    const inStrides = computeStrides(tensor.shape);
    const walk = (d, offset) => {
      if (d === tensor.ndim) {
        outData.push(tensor.data[offset]);
        return;
      }
      for (const idx of dimIndices[d]) {
        walk(d + 1, offset + idx * inStrides[d]);
      }
    };
    walk(0, 0);
    return new Tensor(outData, outShape, tensor.dtype);
  }

  function parseShapeArgs(args) {
    if (args.length === 1 && Array.isArray(args[0])) return args[0];
    return args;
  }

  const torch = {
    float32: DTYPE_FLOAT32,
    float: DTYPE_FLOAT32,
    int64: DTYPE_INT64,
    long: DTYPE_INT64,
    bool: DTYPE_BOOL,
    Tensor,

    tensor(data, kwargs = {}) {
      const shape = inferNestedShape(data);
      const flat = [];
      flattenNested(data, flat);
      const dtype = normalizeDtype(kwargs.dtype) || inferDtypeFromFlat(flat);
      return new Tensor(flat, shape, dtype);
    },

    zeros(...args) {
      let kwargs = {};
      if (args.length > 0 && args[args.length - 1] && args[args.length - 1].__kwargs) {
        kwargs = args.pop();
      }
      const shape = parseShapeArgs(args);
      const dtype = normalizeDtype(kwargs.dtype) || DTYPE_FLOAT32;
      return new Tensor(new Array(numelOf(shape)).fill(0), shape, dtype);
    },

    ones(...args) {
      let kwargs = {};
      if (args.length > 0 && args[args.length - 1] && args[args.length - 1].__kwargs) {
        kwargs = args.pop();
      }
      const shape = parseShapeArgs(args);
      const dtype = normalizeDtype(kwargs.dtype) || DTYPE_FLOAT32;
      return new Tensor(new Array(numelOf(shape)).fill(1), shape, dtype);
    },

    full(shape, fillValue, kwargs = {}) {
      const s = Array.isArray(shape) ? shape : [shape];
      const dtype = normalizeDtype(kwargs.dtype) || (typeof fillValue === 'boolean' ? DTYPE_BOOL : (Number.isInteger(fillValue) ? DTYPE_INT64 : DTYPE_FLOAT32));
      return new Tensor(new Array(numelOf(s)).fill(fillValue), s, dtype);
    },

    zeros_like(t, kwargs = {}) {
      return torch.zeros([...t.shape], { __kwargs: true, dtype: kwargs.dtype || t.dtype });
    },

    ones_like(t, kwargs = {}) {
      return torch.ones([...t.shape], { __kwargs: true, dtype: kwargs.dtype || t.dtype });
    },

    arange(...args) {
      let kwargs = {};
      if (args.length > 0 && args[args.length - 1] && args[args.length - 1].__kwargs) {
        kwargs = args.pop();
      }
      const [start, end, step] = args;
      let s = 0, e = start, st = 1;
      if (end !== undefined) {
        s = start;
        e = end;
        if (step !== undefined) st = step;
      }
      if (st === 0) throw new TorchError('RuntimeError', 'step must not be zero');
      const data = [];
      if (st > 0) {
        for (let v = s; v < e; v += st) data.push(v);
      } else {
        for (let v = s; v > e; v += st) data.push(v);
      }
      const dtype = normalizeDtype(kwargs.dtype) || (Number.isInteger(s) && Number.isInteger(e) && Number.isInteger(st) ? DTYPE_INT64 : DTYPE_FLOAT32);
      return new Tensor(data, [data.length], dtype);
    },

    eye(...args) {
      let kwargs = {};
      if (args.length > 0 && args[args.length - 1] && args[args.length - 1].__kwargs) {
        kwargs = args.pop();
      }
      const [n, m] = args;
      const cols = m === undefined ? n : m;
      const data = new Array(n * cols).fill(0);
      for (let i = 0; i < Math.min(n, cols); i++) {
        data[i * cols + i] = 1;
      }
      const dtype = normalizeDtype(kwargs.dtype) || DTYPE_FLOAT32;
      return new Tensor(data, [n, cols], dtype);
    },

    tril(t, kwargs = {}) {
      const diag = typeof kwargs === 'number' ? kwargs : (kwargs.diagonal ?? 0);
      return t.tril(diag);
    },

    triu(t, kwargs = {}) {
      const diag = typeof kwargs === 'number' ? kwargs : (kwargs.diagonal ?? 0);
      return t.triu(diag);
    },

    sqrt(t) {
      if (typeof t === 'number') return Math.sqrt(t);
      const out = t.data.map((v) => Math.sqrt(v));
      return new Tensor(out, [...t.shape], DTYPE_FLOAT32);
    },

    softmax(t, kwargs = {}) {
      const dim = typeof kwargs === 'number' ? kwargs : kwargs.dim;
      return t.softmax(dim);
    },

    cat(tensors, kwargs = {}) {
      const dim = normalizeDim(typeof kwargs === 'number' ? kwargs : (kwargs.dim ?? 0), tensors[0].ndim);
      const baseShape = [...tensors[0].shape];
      let totalDim = 0;
      for (const t of tensors) {
        if (t.ndim !== tensors[0].ndim) throw new TorchError('RuntimeError', 'Tensors must have same number of dimensions');
        for (let d = 0; d < baseShape.length; d++) {
          if (d !== dim && t.shape[d] !== baseShape[d]) {
            throw new TorchError('RuntimeError', `Sizes of tensors must match except in dimension ${dim}`);
          }
        }
        totalDim += t.shape[dim];
      }
      const outShape = [...baseShape];
      outShape[dim] = totalDim;
      const outStrides = computeStrides(outShape);
      const outData = new Array(numelOf(outShape));
      let offsetDim = 0;
      for (const t of tensors) {
        const s = computeStrides(t.shape);
        for (let i = 0; i < t.numel(); i++) {
          const coords = coordsFromFlat(i, s, t.shape);
          coords[dim] += offsetDim;
          outData[flatFromCoords(coords, outStrides)] = t.data[i];
        }
        offsetDim += t.shape[dim];
      }
      return new Tensor(outData, outShape, tensors[0].dtype);
    },

    stack(tensors, kwargs = {}) {
      const dim = typeof kwargs === 'number' ? kwargs : (kwargs.dim ?? 0);
      return torch.cat(tensors.map((t) => t.unsqueeze(dim)), { dim });
    },

    matmul(a, b) {
      if (!(a instanceof Tensor) || !(b instanceof Tensor)) {
        throw new TorchError('TypeError', 'matmul expects Tensor arguments');
      }
      if (a.ndim === 1 && b.ndim === 1) {
        if (a.shape[0] !== b.shape[0]) throw new TorchError('RuntimeError', `size mismatch: ${a.shape[0]} vs ${b.shape[0]}`);
        let sum = 0;
        for (let i = 0; i < a.shape[0]; i++) sum += a.data[i] * b.data[i];
        return new Tensor([sum], [], a.dtype);
      }
      if (a.ndim < 2 || b.ndim < 2) {
        throw new TorchError('RuntimeError', `matmul requires >=2D tensors for batched matmul, got ${a.ndim}D and ${b.ndim}D`);
      }
      const M = a.shape[a.ndim - 2];
      const K1 = a.shape[a.ndim - 1];
      const K2 = b.shape[b.ndim - 2];
      const N = b.shape[b.ndim - 1];
      if (K1 !== K2) {
        throw new TorchError('RuntimeError', `mat1 and mat2 shapes cannot be multiplied (${a.shape.join('x')} and ${b.shape.join('x')})`);
      }
      const batchA = a.shape.slice(0, -2);
      const batchB = b.shape.slice(0, -2);
      const outBatch = broadcastShapes(batchA, batchB);
      const outShape = [...outBatch, M, N];

      const batchNumel = numelOf(outBatch);
      const outData = new Array(batchNumel * M * N);

      const padBatchStrides = (t) => {
        const bShape = t.shape.slice(0, -2);
        const s = computeStrides(t.shape).slice(0, -2);
        const padded = new Array(outBatch.length).fill(0);
        const off = outBatch.length - bShape.length;
        for (let i = 0; i < bShape.length; i++) {
          padded[off + i] = bShape[i] === 1 ? 0 : s[i];
        }
        return padded;
      };

      const sa = padBatchStrides(a);
      const sb = padBatchStrides(b);
      const outBatchStrides = computeStrides(outBatch);

      for (let bi = 0; bi < batchNumel; bi++) {
        const bCoords = coordsFromFlat(bi, outBatchStrides, outBatch);
        let baseA = 0, baseB = 0;
        for (let d = 0; d < outBatch.length; d++) {
          baseA += bCoords[d] * sa[d];
          baseB += bCoords[d] * sb[d];
        }
        const baseOut = bi * M * N;
        for (let r = 0; r < M; r++) {
          for (let c = 0; c < N; c++) {
            let acc = 0;
            for (let k = 0; k < K1; k++) {
              acc += a.data[baseA + r * K1 + k] * b.data[baseB + k * N + c];
            }
            outData[baseOut + r * N + c] = acc;
          }
        }
      }
      const outDtype = a.dtype === DTYPE_FLOAT32 || b.dtype === DTYPE_FLOAT32 ? DTYPE_FLOAT32 : a.dtype;
      return new Tensor(outData, outShape, outDtype);
    }
  };

  // --- Mini Python Tokenizer & Parser ---
  const KEYWORDS = new Set(['True', 'False', 'None', 'and', 'or', 'not']);

  function tokenizePython(src) {
    const tokens = [];
    let i = 0;
    while (i < src.length) {
      const ch = src[i];
      if (ch === ' ' || ch === '\t' || ch === '\r') { i++; continue; }
      if (ch === '\n') { tokens.push({ type: 'NEWLINE', val: '\n' }); i++; continue; }
      if (ch === '#') {
        while (i < src.length && src[i] !== '\n') i++;
        continue;
      }
      if (ch === '.' && src.slice(i, i + 3) === '...') {
        tokens.push({ type: 'ELLIPSIS', val: '...' });
        i += 3;
        continue;
      }
      if ((ch >= '0' && ch <= '9') || (ch === '.' && i + 1 < src.length && src[i + 1] >= '0' && src[i + 1] <= '9')) {
        let j = i;
        while (j < src.length && /[0-9.eE]/.test(src[j])) {
          j++;
        }
        if ((src[j - 1] === 'e' || src[j - 1] === 'E') && (src[j] === '-' || src[j] === '+')) {
          j++;
          while (j < src.length && /[0-9]/.test(src[j])) j++;
        }
        tokens.push({ type: 'NUM', val: Number(src.slice(i, j)) });
        i = j;
        continue;
      }
      if (ch === '"' || ch === "'") {
        const quote = ch;
        let j = i + 1;
        let str = '';
        while (j < src.length && src[j] !== quote) {
          if (src[j] === '\\' && j + 1 < src.length) {
            str += src[j + 1];
            j += 2;
          } else {
            str += src[j];
            j++;
          }
        }
        if (j >= src.length) throw new TorchError('SyntaxError', 'unterminated string literal');
        tokens.push({ type: 'STR', val: str });
        i = j + 1;
        continue;
      }
      if (/[a-zA-Z_]/.test(ch)) {
        let j = i;
        while (j < src.length && /[a-zA-Z0-9_]/.test(src[j])) j++;
        const word = src.slice(i, j);
        tokens.push({ type: KEYWORDS.has(word) ? 'KW' : 'ID', val: word });
        i = j;
        continue;
      }
      const two = src.slice(i, i + 2);
      if (['==', '!=', '<=', '>=', '**', '//'].includes(two)) {
        tokens.push({ type: 'OP', val: two });
        i += 2;
        continue;
      }
      if ('+-*/@%=<>~.,:()[]'.includes(ch)) {
        tokens.push({ type: 'OP', val: ch });
        i++;
        continue;
      }
      throw new TorchError('SyntaxError', `invalid syntax near '${ch}'`);
    }
    tokens.push({ type: 'EOF', val: '' });
    return tokens;
  }

  function parseAndEval(code, env, stdout) {
    const tokens = tokenizePython(code);
    let pos = 0;
    const peek = () => tokens[pos];
    const next = () => tokens[pos++];
    const match = (type, val) => {
      const t = peek();
      if (t.type === type && (val === undefined || t.val === val)) {
        pos++;
        return true;
      }
      return false;
    };
    const expect = (type, val) => {
      const t = peek();
      if (t.type === type && (val === undefined || t.val === val)) {
        pos++;
        return t;
      }
      throw new TorchError('SyntaxError', `expected '${val || type}' but got '${t.val || t.type}'`);
    };

    function parseProgram() {
      let lastVal = undefined;
      while (peek().type !== 'EOF') {
        while (match('NEWLINE')) {}
        if (peek().type === 'EOF') break;
        lastVal = parseStatement();
        while (match('NEWLINE')) {}
      }
      return lastVal;
    }

    function parseStatement() {
      if (peek().type === 'ID' && tokens[pos + 1] && tokens[pos + 1].type === 'OP' && tokens[pos + 1].val === '=') {
        const name = next().val;
        next(); // '='
        const val = parseExpr();
        env[name] = val;
        return val;
      }
      return parseExpr();
    }

    function parseExpr() { return parseOr(); }

    function parseOr() {
      let left = parseAnd();
      while (match('KW', 'or')) {
        const right = parseAnd();
        left = left || right;
      }
      return left;
    }

    function parseAnd() {
      let left = parseNot();
      while (match('KW', 'and')) {
        const right = parseNot();
        left = left && right;
      }
      return left;
    }

    function parseNot() {
      if (match('KW', 'not')) return !parseNot();
      return parseCmp();
    }

    function parseCmp() {
      let left = parseAdd();
      const ops = ['==', '!=', '<', '<=', '>', '>='];
      while (peek().type === 'OP' && ops.includes(peek().val)) {
        const op = next().val;
        const right = parseAdd();
        if (left instanceof Tensor || right instanceof Tensor) {
          left = elementwiseOp(left, right, (a, b) => {
            if (op === '==') return a === b ? 1 : 0;
            if (op === '!=') return a !== b ? 1 : 0;
            if (op === '<') return a < b ? 1 : 0;
            if (op === '<=') return a <= b ? 1 : 0;
            if (op === '>') return a > b ? 1 : 0;
            return a >= b ? 1 : 0;
          }, DTYPE_BOOL);
        } else {
          if (op === '==') left = left === right;
          else if (op === '!=') left = left !== right;
          else if (op === '<') left = left < right;
          else if (op === '<=') left = left <= right;
          else if (op === '>') left = left > right;
          else left = left >= right;
        }
      }
      return left;
    }

    function parseAdd() {
      let left = parseMul();
      while (peek().type === 'OP' && (peek().val === '+' || peek().val === '-')) {
        const op = next().val;
        const right = parseMul();
        if (left instanceof Tensor || right instanceof Tensor) {
          left = elementwiseOp(left, right, op === '+' ? (a, b) => a + b : (a, b) => a - b);
        } else {
          left = op === '+' ? left + right : left - right;
        }
      }
      return left;
    }

    function parseMul() {
      let left = parseUnary();
      while (peek().type === 'OP' && ['*', '/', '//', '%', '@'].includes(peek().val)) {
        const op = next().val;
        const right = parseUnary();
        if (op === '@') {
          left = torch.matmul(left, right);
        } else if (left instanceof Tensor || right instanceof Tensor) {
          if (op === '*') left = elementwiseOp(left, right, (a, b) => a * b);
          else if (op === '/') left = elementwiseOp(left, right, (a, b) => a / b, DTYPE_FLOAT32);
          else if (op === '//') left = elementwiseOp(left, right, (a, b) => Math.floor(a / b));
          else left = elementwiseOp(left, right, (a, b) => a % b);
        } else {
          if (op === '*') left = left * right;
          else if (op === '/') left = left / right;
          else if (op === '//') left = Math.floor(left / right);
          else left = left % right;
        }
      }
      return left;
    }

    function parseUnary() {
      if (match('OP', '-')) {
        const v = parseUnary();
        return v instanceof Tensor ? elementwiseOp(0, v, (_, b) => -b) : -v;
      }
      if (match('OP', '+')) return parseUnary();
      if (match('OP', '~')) {
        const v = parseUnary();
        if (v instanceof Tensor && v.dtype === DTYPE_BOOL) {
          return new Tensor(v.data.map((x) => (x ? 0 : 1)), [...v.shape], DTYPE_BOOL);
        }
        return ~v;
      }
      return parsePow();
    }

    function parsePow() {
      let base = parsePostfix();
      if (match('OP', '**')) {
        const exp = parseUnary();
        if (base instanceof Tensor || exp instanceof Tensor) {
          return elementwiseOp(base, exp, (a, b) => Math.pow(a, b));
        }
        return Math.pow(base, exp);
      }
      return base;
    }

    function parsePostfix() {
      let obj = parsePrimary();
      while (true) {
        if (match('OP', '.')) {
          const prop = expect('ID').val;
          if (match('OP', '(')) {
            const { posArgs, kwArgs } = parseCallArgs();
            obj = invokeMethod(obj, prop, posArgs, kwArgs);
          } else {
            obj = obj[prop];
            if (obj === undefined) throw new TorchError('AttributeError', `object has no attribute '${prop}'`);
          }
        } else if (match('OP', '(')) {
          const { posArgs, kwArgs } = parseCallArgs();
          if (typeof obj !== 'function') throw new TorchError('TypeError', 'object is not callable');
          const hasKw = Object.keys(kwArgs).length > 0;
          if (hasKw) {
            kwArgs.__kwargs = true;
            obj = obj(...posArgs, kwArgs);
          } else {
            obj = obj(...posArgs);
          }
        } else if (match('OP', '[')) {
          const specs = parseIndexList();
          if (obj instanceof Tensor) {
            obj = sliceTensor(obj, specs);
          } else if (Array.isArray(obj)) {
            if (specs.length !== 1 || specs[0].kind !== 'index') throw new TorchError('TypeError', 'list indices must be integers');
            obj = obj[specs[0].val];
          } else {
            throw new TorchError('TypeError', 'object is not subscriptable');
          }
        } else {
          break;
        }
      }
      return obj;
    }

    function parseCallArgs() {
      const posArgs = [];
      const kwArgs = {};
      if (!match('OP', ')')) {
        do {
          if (peek().type === 'OP' && peek().val === ')') break;
          if (peek().type === 'ID' && tokens[pos + 1] && tokens[pos + 1].type === 'OP' && tokens[pos + 1].val === '=') {
            const k = next().val;
            next(); // '='
            kwArgs[k] = parseExpr();
          } else {
            posArgs.push(parseExpr());
          }
        } while (match('OP', ','));
        expect('OP', ')');
      }
      return { posArgs, kwArgs };
    }

    function parseIndexList() {
      const specs = [];
      do {
        if (match('ELLIPSIS')) {
          specs.push({ kind: 'ellipsis' });
        } else if (match('OP', ':')) {
          let stop = null;
          if (peek().type !== 'OP' || (peek().val !== ',' && peek().val !== ']')) {
            stop = parseExpr();
          }
          specs.push({ kind: 'slice', start: null, stop, step: 1 });
        } else {
          const first = parseExpr();
          if (match('OP', ':')) {
            let stop = null;
            if (peek().type !== 'OP' || (peek().val !== ',' && peek().val !== ']')) {
              stop = parseExpr();
            }
            specs.push({ kind: 'slice', start: first, stop, step: 1 });
          } else {
            specs.push({ kind: 'index', val: first });
          }
        }
      } while (match('OP', ','));
      expect('OP', ']');
      return specs;
    }

    function invokeMethod(obj, name, posArgs, kwArgs) {
      if (obj instanceof Tensor) {
        if (name === 'sum' || name === 'mean') {
          const dim = posArgs[0] !== undefined ? posArgs[0] : kwArgs.dim;
          const keepdim = posArgs[1] !== undefined ? posArgs[1] : (kwArgs.keepdim ?? false);
          return obj[name](dim, keepdim);
        }
        if (name === 'softmax') {
          const dim = posArgs[0] !== undefined ? posArgs[0] : kwArgs.dim;
          return obj.softmax(dim);
        }
        if (name === 'tril' || name === 'triu') {
          const diag = posArgs[0] !== undefined ? posArgs[0] : (kwArgs.diagonal ?? 0);
          return obj[name](diag);
        }
        if (name === 'to') {
          return obj.to(posArgs[0] || kwArgs.dtype);
        }
        if (typeof obj[name] === 'function') {
          return obj[name](...posArgs);
        }
        throw new TorchError('AttributeError', `'Tensor' object has no attribute '${name}'`);
      }
      if (typeof obj[name] === 'function') {
        const hasKw = Object.keys(kwArgs).length > 0;
        if (hasKw) {
          kwArgs.__kwargs = true;
          return obj[name](...posArgs, kwArgs);
        }
        return obj[name](...posArgs);
      }
      throw new TorchError('AttributeError', `object has no attribute '${name}'`);
    }

    function parsePrimary() {
      const t = peek();
      if (t.type === 'NUM') { next(); return t.val; }
      if (t.type === 'STR') { next(); return t.val; }
      if (t.type === 'KW') {
        next();
        if (t.val === 'True') return true;
        if (t.val === 'False') return false;
        if (t.val === 'None') return null;
      }
      if (t.type === 'ID') {
        next();
        if (t.val in env) return env[t.val];
        throw new TorchError('NameError', `name '${t.val}' is not defined`);
      }
      if (match('OP', '[')) {
        const items = [];
        if (!match('OP', ']')) {
          do {
            if (peek().type === 'OP' && peek().val === ']') break;
            items.push(parseExpr());
          } while (match('OP', ','));
          expect('OP', ']');
        }
        return items;
      }
      if (match('OP', '(')) {
        if (match('OP', ')')) return [];
        const first = parseExpr();
        if (match('OP', ',')) {
          const tuple = [first];
          if (!match('OP', ')')) {
            do {
              if (peek().type === 'OP' && peek().val === ')') break;
              tuple.push(parseExpr());
            } while (match('OP', ','));
            expect('OP', ')');
          }
          return tuple;
        }
        expect('OP', ')');
        return first;
      }
      throw new TorchError('SyntaxError', `unexpected token '${t.val || t.type}'`);
    }

    return parseProgram();
  }

  function geluScalar(x) {
    return 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x * x * x)));
  }

  const F = {
    softmax(t, kwargs = {}) {
      const dim = typeof kwargs === 'number' ? kwargs : kwargs.dim;
      return t.softmax(dim);
    },
    relu(t) {
      if (!(t instanceof Tensor)) throw new TorchError('TypeError', 'relu() expects a Tensor');
      return new Tensor(t.data.map((v) => (v > 0 ? v : 0)), [...t.shape], DTYPE_FLOAT32);
    },
    gelu(t) {
      if (!(t instanceof Tensor)) throw new TorchError('TypeError', 'gelu() expects a Tensor');
      return new Tensor(t.data.map((v) => geluScalar(v)), [...t.shape], DTYPE_FLOAT32);
    }
  };

  const nn = {
    Linear(inFeatures, outFeatures, kwargs = {}) {
      const useBias = kwargs.bias !== undefined ? kwargs.bias : true;
      const wData = new Array(outFeatures * inFeatures);
      for (let r = 0; r < outFeatures; r++) {
        for (let c = 0; c < inFeatures; c++) {
          wData[r * inFeatures + c] = Number((Math.sin((r * inFeatures + c + 1) * 0.7) * 0.5).toFixed(4));
        }
      }
      const weight = new Tensor(wData, [outFeatures, inFeatures], DTYPE_FLOAT32);
      const bias = useBias ? new Tensor(new Array(outFeatures).fill(0.1), [outFeatures], DTYPE_FLOAT32) : null;

      const layer = function (x) {
        if (!(x instanceof Tensor)) throw new TorchError('TypeError', 'Linear expects a Tensor input');
        if (x.shape[x.ndim - 1] !== inFeatures) {
          throw new TorchError('RuntimeError', `mat1 and mat2 shapes cannot be multiplied (${x.shape.join('x')} and ${inFeatures}x${outFeatures})`);
        }
        let out = torch.matmul(x, weight.T);
        if (bias) out = elementwiseOp(out, bias, (a, b) => a + b, DTYPE_FLOAT32);
        return out;
      };
      layer.weight = weight;
      layer.bias = bias;
      return layer;
    },

    LayerNorm(normalizedShape, kwargs = {}) {
      const eps = kwargs.eps !== undefined ? kwargs.eps : 1e-5;
      const normDim = Array.isArray(normalizedShape) ? normalizedShape[normalizedShape.length - 1] : normalizedShape;
      const weight = new Tensor(new Array(normDim).fill(1), [normDim], DTYPE_FLOAT32);
      const bias = new Tensor(new Array(normDim).fill(0), [normDim], DTYPE_FLOAT32);

      const layer = function (x) {
        if (!(x instanceof Tensor)) throw new TorchError('TypeError', 'LayerNorm expects a Tensor input');
        const D = x.shape[x.ndim - 1];
        if (D !== normDim) {
          throw new TorchError('RuntimeError', `Given normalized_shape=[${normDim}], expected input with shape [*, ${normDim}], but got input of size [${x.shape.join(', ')}]`);
        }
        const src = x.dtype === DTYPE_FLOAT32 ? x : x.float();
        const out = new Array(src.numel());
        for (let base = 0; base < src.numel(); base += D) {
          let sum = 0;
          for (let i = 0; i < D; i++) sum += src.data[base + i];
          const mean = sum / D;
          let varSum = 0;
          for (let i = 0; i < D; i++) {
            const diff = src.data[base + i] - mean;
            varSum += diff * diff;
          }
          const invStd = 1 / Math.sqrt(varSum / D + eps);
          for (let i = 0; i < D; i++) {
            out[base + i] = ((src.data[base + i] - mean) * invStd) * weight.data[i] + bias.data[i];
          }
        }
        return new Tensor(out, [...src.shape], DTYPE_FLOAT32);
      };
      layer.weight = weight;
      layer.bias = bias;
      return layer;
    },

    Embedding(numEmbeddings, embeddingDim) {
      const wData = new Array(numEmbeddings * embeddingDim);
      for (let r = 0; r < numEmbeddings; r++) {
        for (let c = 0; c < embeddingDim; c++) {
          wData[r * embeddingDim + c] = Number((Math.sin((r * embeddingDim + c + 1) * 0.9) * 0.5).toFixed(4));
        }
      }
      const weight = new Tensor(wData, [numEmbeddings, embeddingDim], DTYPE_FLOAT32);

      const layer = function (indices) {
        if (!(indices instanceof Tensor)) throw new TorchError('TypeError', 'Embedding expects a Tensor of indices');
        const outShape = [...indices.shape, embeddingDim];
        const outData = new Array(indices.numel() * embeddingDim);
        for (let i = 0; i < indices.numel(); i++) {
          const idx = Math.trunc(indices.data[i]);
          if (idx < 0 || idx >= numEmbeddings) {
            throw new TorchError('IndexError', `index out of range in self: ${idx} not in [0, ${numEmbeddings})`);
          }
          for (let c = 0; c < embeddingDim; c++) {
            outData[i * embeddingDim + c] = weight.data[idx * embeddingDim + c];
          }
        }
        return new Tensor(outData, outShape, DTYPE_FLOAT32);
      };
      layer.weight = weight;
      return layer;
    },

    ReLU() {
      return (x) => F.relu(x);
    },

    GELU() {
      return (x) => F.gelu(x);
    }
  };

  torch.nn = nn;
  torch.relu = F.relu;

  function createBaseEnv(stdout) {
    const math = {
      sqrt: (x) => Math.sqrt(x)
    };
    return {
      torch,
      nn,
      F,
      math,
      float: (v) => {
        if (v === '-inf') return -Infinity;
        if (v === 'inf') return Infinity;
        return Number(v);
      },
      int: (v) => Math.trunc(Number(v)),
      len: (v) => (v instanceof Tensor ? v.shape[0] : v.length),
      print: (...args) => {
        stdout.push(args.map((a) => (a instanceof Tensor ? a.toString() : String(a))).join(' '));
      }
    };
  }

  function runScript(code) {
    const stdout = [];
    const env = createBaseEnv(stdout);
    try {
      parseAndEval(code, env, stdout);
      return { ok: true, env, stdout };
    } catch (err) {
      return {
        ok: false,
        env,
        stdout,
        errorType: err.errorType || 'Error',
        errorMessage: err.message
      };
    }
  }

  function tensorsEqual(actual, expected, opts = {}) {
    if (!(actual instanceof Tensor)) {
      return { match: false, reason: `Expected a Tensor, but got ${typeof actual}` };
    }
    if (actual.shape.length !== expected.shape.length || actual.shape.some((d, i) => d !== expected.shape[i])) {
      return {
        match: false,
        reason: `Shape mismatch: expected ${expected.shape.toString()}, got ${actual.shape.toString()}`
      };
    }
    if (opts.checkDtype && actual.dtype !== expected.dtype) {
      return {
        match: false,
        reason: `Dtype mismatch: expected ${expected.dtype}, got ${actual.dtype}`
      };
    }
    const tol = opts.tol ?? 1e-4;
    for (let i = 0; i < expected.data.length; i++) {
      const a = actual.data[i];
      const e = expected.data[i];
      if (a === e) continue;
      if (Number.isNaN(a) && Number.isNaN(e)) continue;
      if (Math.abs(a - e) > tol || !Number.isFinite(a) || !Number.isFinite(e)) {
        return {
          match: false,
          reason: `Value mismatch at flat index ${i}: expected ${formatNumber(e, expected.dtype)}, got ${formatNumber(a, actual.dtype)}`
        };
      }
    }
    return { match: true };
  }

  global.TorchSim = {
    torch,
    Tensor,
    runScript,
    tensorsEqual,
    formatNumber
  };
})(window);
