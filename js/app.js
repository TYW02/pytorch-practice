(function () {
  'use strict';

  const STORAGE_KEY = 'pytorch_ide_quest_v1';
  const chapters = window.PYTORCH_CURRICULUM;
  const allLessons = [];
  chapters.forEach((ch) => ch.lessons.forEach((l) => allLessons.push({ ...l, chapterId: ch.id, chapterLabel: ch.label, chapterFolder: ch.title })));

  let state = loadState();
  let hintIndex = 0;
  let lastRunResult = null;
  let activeTermTab = 'terminal';
  const collapsedFolders = new Set();

  function loadState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        return {
          solvedIds: Array.isArray(parsed.solvedIds) ? parsed.solvedIds : [],
          answers: parsed.answers || {},
          unlockAll: Boolean(parsed.unlockAll),
          currentLessonId: parsed.currentLessonId || allLessons[0].id,
          openTabs: Array.isArray(parsed.openTabs) && parsed.openTabs.length ? parsed.openTabs : [allLessons[0].id]
        };
      }
    } catch (_) {}
    return {
      solvedIds: [],
      answers: {},
      unlockAll: false,
      currentLessonId: allLessons[0].id,
      openTabs: [allLessons[0].id]
    };
  }

  function saveState() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (_) {}
  }

  function getLessonById(id) {
    return allLessons.find((l) => l.id === id) || allLessons[0];
  }

  function isLessonUnlocked(lessonId) {
    if (state.unlockAll) return true;
    const idx = allLessons.findIndex((l) => l.id === lessonId);
    if (idx <= 0) return true;
    return state.solvedIds.includes(allLessons[idx - 1].id);
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  // Syntax highlight a single line (without blanks)
  function highlightPythonSegment(text) {
    const tokenRegex = /(#.*$)|('[^']*'|"[^"]*")|\b(torch|nn|F|math|float|int|print|True|False|None|dtype|dim|keepdim)\b|\b(tensor|zeros|ones|full|arange|tril|triu|view|reshape|unsqueeze|squeeze|transpose|permute|mean|sum|softmax|masked_fill|sqrt|matmul|Linear|LayerNorm|Embedding|ReLU|GELU|relu|gelu)\b|\b(\d+(?:\.\d+)?)\b/gm;
    let out = '';
    let lastIndex = 0;
    let m;
    while ((m = tokenRegex.exec(text)) !== null) {
      if (m.index > lastIndex) {
        out += escapeHtml(text.slice(lastIndex, m.index));
      }
      if (m[1]) out += `<span class="tok-cmt">${escapeHtml(m[1])}</span>`;
      else if (m[2]) out += `<span class="tok-str">${escapeHtml(m[2])}</span>`;
      else if (m[3]) out += `<span class="tok-kw">${escapeHtml(m[3])}</span>`;
      else if (m[4]) out += `<span class="tok-fn">${escapeHtml(m[4])}</span>`;
      else if (m[5]) out += `<span class="tok-num">${escapeHtml(m[5])}</span>`;
      lastIndex = tokenRegex.lastIndex;
    }
    if (lastIndex < text.length) {
      out += escapeHtml(text.slice(lastIndex));
    }
    return out;
  }

  function renderExplorer() {
    const tree = document.getElementById('explorer-tree');
    tree.innerHTML = '';

    chapters.forEach((ch) => {
      const folder = document.createElement('div');
      const isCollapsed = collapsedFolders.has(ch.id);

      const header = document.createElement('div');
      header.className = 'folder-header';
      header.innerHTML = `<span class="folder-chevron">${isCollapsed ? '&#9654;' : '&#9660;'}</span><span>${ch.title}</span>`;
      header.addEventListener('click', () => {
        if (collapsedFolders.has(ch.id)) collapsedFolders.delete(ch.id);
        else collapsedFolders.add(ch.id);
        renderExplorer();
      });
      folder.appendChild(header);

      if (!isCollapsed) {
        ch.lessons.forEach((lesson) => {
          const unlocked = isLessonUnlocked(lesson.id);
          const solved = state.solvedIds.includes(lesson.id);
          const active = state.currentLessonId === lesson.id;

          const item = document.createElement('div');
          item.className = `file-item${active ? ' active' : ''}${!unlocked ? ' locked' : ''}`;
          const badge = lesson.isTest
            ? '<span class="py-badge test-badge">TEST</span>'
            : '<span class="py-badge">PY</span>';
          const status = solved
            ? '<span class="status-icon solved" title="Solved">&#10003;</span>'
            : !unlocked
            ? '<span class="status-icon locked-icon" title="Locked">&#128274;</span>'
            : '';

          item.innerHTML = `
            <div class="file-item-left">${badge}<span class="file-name">${lesson.filename}</span></div>
            ${status}
          `;
          if (unlocked) {
            item.addEventListener('click', () => selectLesson(lesson.id));
          }
          folder.appendChild(item);
        });
      }
      tree.appendChild(folder);
    });

    const solvedCount = state.solvedIds.length;
    document.getElementById('progress-pill').textContent = `${solvedCount} / ${allLessons.length}`;
    document.getElementById('status-passed').textContent = `${solvedCount} / ${allLessons.length} Solved`;
  }

  function renderTabs() {
    const bar = document.getElementById('tabs-bar');
    bar.innerHTML = '';
    state.openTabs.forEach((id) => {
      const lesson = getLessonById(id);
      const tab = document.createElement('div');
      tab.className = `editor-tab${id === state.currentLessonId ? ' active' : ''}`;
      tab.innerHTML = `
        <span class="py-badge ${lesson.isTest ? 'test-badge' : ''}">${lesson.isTest ? 'TEST' : 'PY'}</span>
        <span>${lesson.filename}</span>
        ${state.openTabs.length > 1 ? '<span class="tab-close" title="Close">&times;</span>' : ''}
      `;
      tab.addEventListener('click', (e) => {
        if (e.target.classList.contains('tab-close')) {
          e.stopPropagation();
          closeTab(id);
        } else {
          selectLesson(id);
        }
      });
      bar.appendChild(tab);
    });
  }

  function closeTab(id) {
    state.openTabs = state.openTabs.filter((t) => t !== id);
    if (state.currentLessonId === id) {
      state.currentLessonId = state.openTabs[state.openTabs.length - 1] || allLessons[0].id;
    }
    saveState();
    renderAll();
  }

  function selectLesson(id) {
    if (!isLessonUnlocked(id)) return;
    state.currentLessonId = id;
    if (!state.openTabs.includes(id)) state.openTabs.push(id);
    hintIndex = 0;
    lastRunResult = null;
    saveState();
    renderAll();
  }

  function renderEditor() {
    const lesson = getLessonById(state.currentLessonId);
    const gutter = document.getElementById('editor-gutter');
    const surface = document.getElementById('code-surface');
    const savedAnswers = state.answers[lesson.id] || {};

    document.getElementById('breadcrumb-path').textContent = `pytorch-quest > ${lesson.chapterFolder} > ${lesson.filename}`;
    const badge = document.getElementById('lesson-badge');
    badge.textContent = lesson.isTest ? 'CHAPTER TEST' : 'LESSON';
    badge.className = `lesson-badge${lesson.isTest ? ' chapter-test' : ''}`;
    document.getElementById('status-chapter').textContent = lesson.chapterLabel;

    const lines = lesson.template.split('\n');
    gutter.innerHTML = lines.map((_, i) => `<div>${i + 1}</div>`).join('');
    surface.innerHTML = '';

    const blankPattern = /\{\{([a-zA-Z0-9_]+)\}\}/g;
    lines.forEach((line) => {
      const lineEl = document.createElement('div');
      lineEl.className = 'code-line';

      let lastIdx = 0;
      let match;
      while ((match = blankPattern.exec(line)) !== null) {
        if (match.index > lastIdx) {
          const span = document.createElement('span');
          span.innerHTML = highlightPythonSegment(line.slice(lastIdx, match.index));
          lineEl.appendChild(span);
        }
        const blankId = match[1];
        const meta = lesson.blanks[blankId] || { placeholder: '...', width: 90 };
        const input = document.createElement('input');
        input.type = 'text';
        input.className = 'code-blank';
        input.dataset.blankId = blankId;
        input.placeholder = meta.placeholder;
        input.spellcheck = false;
        input.autocomplete = 'off';
        input.value = savedAnswers[blankId] || '';
        input.style.width = Math.max(meta.width, (input.value.length + 2) * 8.5) + 'px';

        input.addEventListener('input', () => {
          if (!state.answers[lesson.id]) state.answers[lesson.id] = {};
          state.answers[lesson.id][blankId] = input.value;
          input.classList.remove('correct', 'incorrect');
          input.style.width = Math.max(meta.width, (input.value.length + 2) * 8.5) + 'px';
          saveState();
        });

        input.addEventListener('keydown', (e) => {
          if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
            e.preventDefault();
            runCurrentLesson();
          } else if (e.key === 'Tab') {
            e.preventDefault();
            const inputs = Array.from(surface.querySelectorAll('.code-blank'));
            const idx = inputs.indexOf(input);
            const nextIdx = e.shiftKey
              ? (idx - 1 + inputs.length) % inputs.length
              : (idx + 1) % inputs.length;
            inputs[nextIdx].focus();
          }
        });

        lineEl.appendChild(input);
        lastIdx = blankPattern.lastIndex;
      }

      if (lastIdx < line.length) {
        const span = document.createElement('span');
        span.innerHTML = highlightPythonSegment(line.slice(lastIdx));
        lineEl.appendChild(span);
      }
      surface.appendChild(lineEl);
    });

    const firstBlank = surface.querySelector('.code-blank');
    if (firstBlank) firstBlank.focus();
  }

  function renderBrief() {
    const lesson = getLessonById(state.currentLessonId);
    document.getElementById('brief-content').innerHTML = lesson.briefHtml;
    const hintBox = document.getElementById('hint-box');
    hintBox.classList.add('hidden');
    hintBox.textContent = '';
  }

  function renderTensorGrid(tensor, maxRows = 6, maxCols = 6) {
    if (!tensor || !(tensor instanceof window.TorchSim.Tensor)) {
      return '<div class="term-cmd">No tensor data</div>';
    }
    let slice = tensor;
    let sliceNote = '';
    while (slice.ndim > 2) {
      slice = window.TorchSim.runScript ? slice : slice;
      // Take index 0 along leading dimensions for preview
      const stride = slice.shape.slice(1).reduce((a, b) => a * b, 1);
      slice = new window.TorchSim.Tensor(slice.data.slice(0, stride), slice.shape.slice(1), slice.dtype);
      sliceNote = ` (showing [0, ...])`;
    }

    const rows = slice.ndim === 0 ? 1 : slice.ndim === 1 ? 1 : Math.min(slice.shape[0], maxRows);
    const cols = slice.ndim === 0 ? 1 : slice.ndim === 1 ? Math.min(slice.shape[0], maxCols) : Math.min(slice.shape[1], maxCols);

    let cellsHtml = '';
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const val = slice.data[r * (slice.ndim <= 1 ? cols : slice.shape[1]) + c];
        const txt = window.TorchSim.formatNumber(val, tensor.dtype);
        let cls = 'tensor-cell';
        if (val === -Infinity) cls += ' neg-inf';
        else if (val === 0) cls += ' zero';
        else if (val >= 1 || (val > 0.4 && val < 1)) cls += ' high';
        cellsHtml += `<div class="${cls}" title="${txt}">${txt}</div>`;
      }
    }

    return `
      <div class="viz-meta" style="margin-bottom:6px;">${tensor.shape.toString()} &bull; ${tensor.dtype}${sliceNote}</div>
      <div class="tensor-grid" style="grid-template-columns: repeat(${cols}, minmax(36px, auto));">${cellsHtml}</div>
    `;
  }

  function renderVisualizer() {
    const lesson = getLessonById(state.currentLessonId);
    const container = document.getElementById('visualizer-content');
    const statusEl = document.getElementById('viz-status');

    const expRes = window.TorchSim.runScript(lesson.expectedCode);
    const expTensor = expRes.env[lesson.targetVar];

    let html = `
      <div class="viz-block">
        <div class="viz-block-header">
          <span class="viz-label">Expected (${lesson.targetVar})</span>
        </div>
        ${renderTensorGrid(expTensor)}
      </div>
    `;

    if (lastRunResult) {
      if (lastRunResult.passed) {
        statusEl.textContent = 'Match!';
        statusEl.className = 'viz-status pass';
      } else {
        statusEl.textContent = 'Mismatch';
        statusEl.className = 'viz-status fail';
      }

      const actualTensor = lastRunResult.actualTensor;
      html += `
        <div class="viz-block">
          <div class="viz-block-header">
            <span class="viz-label">Your Output (${lesson.targetVar})</span>
          </div>
          ${actualTensor instanceof window.TorchSim.Tensor
            ? renderTensorGrid(actualTensor)
            : `<div class="term-fail">${escapeHtml(lastRunResult.errorSummary || 'Not produced')}</div>`}
        </div>
      `;
    } else {
      statusEl.textContent = 'Waiting to run';
      statusEl.className = 'viz-status';
    }

    container.innerHTML = html;
  }

  function appendTerminal(lines) {
    const body = document.getElementById('terminal-body');
    body.innerHTML = lines.join('\n');
    body.scrollTop = body.scrollHeight;
  }

  function runCurrentLesson() {
    const lesson = getLessonById(state.currentLessonId);
    const surface = document.getElementById('code-surface');
    const inputs = Array.from(surface.querySelectorAll('.code-blank'));

    // Check for empty blanks
    const emptyInput = inputs.find((inp) => !inp.value.trim());
    if (emptyInput) {
      emptyInput.classList.add('incorrect');
      emptyInput.focus();
      appendTerminal([
        `<span class="term-cmd">$ python ${lesson.chapterFolder}/${lesson.filename}</span>`,
        `<span class="term-warn">Incomplete code: please fill in all blanks before running.</span>`
      ]);
      return;
    }

    // Assemble code
    let userCode = lesson.template;
    inputs.forEach((inp) => {
      const id = inp.dataset.blankId;
      userCode = userCode.replace(new RegExp(`\\{\\{${id}\\}\\}`, 'g'), inp.value.trim());
    });

    const userRes = window.TorchSim.runScript(userCode);
    const expRes = window.TorchSim.runScript(lesson.expectedCode);
    const expectedTensor = expRes.env[lesson.targetVar];

    const termLines = [`<span class="term-cmd">$ python ${lesson.chapterFolder}/${lesson.filename}</span>`];

    if (!userRes.ok) {
      inputs.forEach((inp) => inp.classList.add('incorrect'));
      termLines.push(`<span class="term-fail">Traceback (most recent call last):</span>`);
      termLines.push(`<span class="term-fail">  File "${lesson.filename}", in &lt;module&gt;</span>`);
      termLines.push(`<span class="term-fail">${escapeHtml(userRes.errorType)}: ${escapeHtml(userRes.errorMessage)}</span>`);
      lastRunResult = { passed: false, actualTensor: null, errorSummary: `${userRes.errorType}: ${userRes.errorMessage}` };
      appendTerminal(termLines);
      renderVisualizer();
      return;
    }

    if (userRes.stdout.length > 0) {
      termLines.push(`<span class="term-tensor">${escapeHtml(userRes.stdout.join('\n'))}</span>`);
    }

    const actualTensor = userRes.env[lesson.targetVar];
    const cmp = window.TorchSim.tensorsEqual(actualTensor, expectedTensor, { checkDtype: lesson.checkDtype });

    if (cmp.match) {
      inputs.forEach((inp) => {
        inp.classList.remove('incorrect');
        inp.classList.add('correct');
      });
      if (!state.solvedIds.includes(lesson.id)) {
        state.solvedIds.push(lesson.id);
        saveState();
      }
      const nextIdx = allLessons.findIndex((l) => l.id === lesson.id) + 1;
      const nextLesson = allLessons[nextIdx];
      termLines.push(`<span class="term-pass">[PASS] ${lesson.title} — Tensor shape ${actualTensor.shape.toString()} &amp; values verified!</span>`);
      if (nextLesson) {
        termLines.push(`<span class="term-info">Next unlocked: ${nextLesson.chapterFolder}/${nextLesson.filename}</span>`);
      } else {
        termLines.push(`<span class="term-pass">All 4 chapters complete! You built Causal Masked Self-Attention from scratch!</span>`);
      }
      lastRunResult = { passed: true, actualTensor };
      renderExplorer();
    } else {
      inputs.forEach((inp) => inp.classList.add('incorrect'));
      termLines.push(`<span class="term-fail">[FAIL] AssertionError: ${escapeHtml(cmp.reason)}</span>`);
      lastRunResult = { passed: false, actualTensor, errorSummary: cmp.reason };
    }

    appendTerminal(termLines);
    renderVisualizer();
  }

  function showHint() {
    const lesson = getLessonById(state.currentLessonId);
    const hintBox = document.getElementById('hint-box');
    if (!lesson.hints || lesson.hints.length === 0) return;
    const text = lesson.hints[Math.min(hintIndex, lesson.hints.length - 1)];
    hintIndex = (hintIndex + 1) % lesson.hints.length;
    hintBox.textContent = `Hint: ${text}`;
    hintBox.classList.remove('hidden');
  }

  function revealSolution() {
    const lesson = getLessonById(state.currentLessonId);
    if (!state.answers[lesson.id]) state.answers[lesson.id] = {};
    Object.keys(lesson.blanks).forEach((bId) => {
      state.answers[lesson.id][bId] = lesson.blanks[bId].solution;
    });
    saveState();
    renderEditor();
  }

  function resetCurrentFile() {
    const lesson = getLessonById(state.currentLessonId);
    delete state.answers[lesson.id];
    lastRunResult = null;
    saveState();
    renderEditor();
    renderVisualizer();
    appendTerminal([`<span class="term-cmd">$ # Cleared ${lesson.filename}</span>`]);
  }

  function renderAll() {
    renderExplorer();
    renderTabs();
    renderEditor();
    renderBrief();
    renderVisualizer();
    const lesson = getLessonById(state.currentLessonId);
    appendTerminal([`<span class="term-cmd">$ # Ready: ${lesson.chapterFolder}/${lesson.filename} — Press Ctrl+Enter to run</span>`]);
  }

  // Event bindings
  document.getElementById('btn-run').addEventListener('click', runCurrentLesson);
  document.getElementById('btn-hint').addEventListener('click', showHint);
  document.getElementById('btn-reveal').addEventListener('click', revealSolution);
  document.getElementById('btn-reset-file').addEventListener('click', resetCurrentFile);
  document.getElementById('btn-clear-term').addEventListener('click', () => {
    document.getElementById('terminal-body').innerHTML = '';
  });

  const unlockToggle = document.getElementById('toggle-unlock-all');
  unlockToggle.checked = state.unlockAll;
  unlockToggle.addEventListener('change', () => {
    state.unlockAll = unlockToggle.checked;
    saveState();
    renderExplorer();
  });

  document.getElementById('btn-reset-progress').addEventListener('click', () => {
    localStorage.removeItem(STORAGE_KEY);
    state = loadState();
    unlockToggle.checked = state.unlockAll;
    lastRunResult = null;
    renderAll();
  });

  document.querySelectorAll('.activity-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.activity-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const view = btn.dataset.view;
      document.getElementById('explorer-tree').classList.toggle('hidden', view !== 'explorer');
      document.getElementById('shortcuts-panel').classList.toggle('hidden', view !== 'shortcuts');
    });
  });

  document.querySelectorAll('.term-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.term-tab').forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
      activeTermTab = tab.dataset.tab;
      if (activeTermTab === 'output' && lastRunResult && lastRunResult.actualTensor) {
        appendTerminal([`<span class="term-tensor">${escapeHtml(lastRunResult.actualTensor.toString())}</span>`]);
      }
    });
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      runCurrentLesson();
    } else if (e.altKey && e.key.toLowerCase() === 'h') {
      e.preventDefault();
      showHint();
    }
  });

  renderAll();
})();
