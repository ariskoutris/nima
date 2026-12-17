// Exercise the live page with Node's built-in runner: node --test tests/live_ui.test.cjs.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {test} = require('node:test');

const html = fs.readFileSync(`${__dirname}/../nima/static/live.html`, 'utf8');
const ENTRY_HEIGHT = 100;  // every feed entry's height in the fake layout

function page() {
  let focused;
  class Element {
    constructor(attrs = {}) {
      this.attrs = attrs;
      this.hidden = 'hidden' in attrs;
      this.textContent = '';
      this.className = attrs.class || '';
      this.children = [];
      this.handlers = {};
      this.style = {};
      this.dataset = {};
      this.value = '';
      this.position = 0;
      this.clientHeight = 200;
      const element = this;
      this.classList = {
        toggle(name, on) {
          const names = new Set(element.className.split(' ').filter(Boolean));
          if (on) names.add(name); else names.delete(name);
          element.className = [...names].join(' ');
        },
        contains: name => element.className.split(' ').includes(name)};
    }
    querySelector(selector) {
      const className = selector.replace('.', '');
      for (const child of this.children) {
        if (typeof child !== 'object') continue;
        if ((child.className || '').split(' ').includes(className)) return child;
        const found = child.querySelector(selector);
        if (found) return found;
      }
      return null;
    }
    replaceWith(node) {
      const siblings = this.parent.children;
      siblings[siblings.indexOf(this)] = node;
      node.parent = this.parent;
    }
    requestSubmit() { this.handlers.submit({preventDefault() {}}); }
    getAttribute(key) { return this.attrs[key]; }
    setAttribute(key, value) { this.attrs[key] = value; }
    addEventListener(key, handler) { this.handlers[key] = handler; }
    append(...nodes) {
      this.children.push(...nodes);
      for (const node of nodes) if (typeof node === 'object') node.parent = this;
    }
    remove() { this.parent.children = this.parent.children.filter(node => node !== this); }
    getBoundingClientRect() { return {height: nodes['feed-view'].hidden ? 0 : ENTRY_HEIGHT}; }
    get isFeed() { return this.attrs.id === 'feed'; }
    get scrollHeight() { return this.isFeed ? nodes['feed-entries'].children.length * ENTRY_HEIGHT : 0; }
    get scrollTop() { return this.isFeed && nodes['feed-view'].hidden ? 0 : this.position; }
    set scrollTop(value) {
      if (this.isFeed && nodes['feed-view'].hidden) return;
      this.position = this.isFeed ? Math.max(0, Math.min(value, this.scrollHeight - this.clientHeight)) : value;
    }
    replaceChildren(...nodes) {
      this.children = nodes;
      for (const node of nodes) if (typeof node === 'object') node.parent = this;
    }
    get childElementCount() { return this.children.length; }
    focus() { focused = this; }
  }
  const nodes = {};
  for (const match of html.matchAll(/<[^>]+\bid="([^"]+)"[^>]*>/g)) {
    const attrs = Object.fromEntries([...match[0].matchAll(/([\w-]+)="([^"]*)"/g)]
      .map(m => [m[1], m[2]]));
    if (/\shidden[\s>]/.test(match[0])) attrs.hidden = '';
    nodes[match[1]] = new Element(attrs);
  }
  const tabs = Object.values(nodes).filter(node => node.attrs.role === 'tab');
  const context = vm.createContext({document: {
    get activeElement() { return focused; },
    getElementById: id => nodes[id],
    querySelectorAll: selector => selector === '[role="tab"]' ? tabs : [],
    createElement: tag => Object.assign(new Element(), {tag})
  }, setTimeout() {}, fetch: () => new Promise(() => {})});
  vm.runInContext(html.split('<script>')[1].split('</script>')[0], context);
  return {nodes, context, focused: () => focused,
    render(state) { context.sample = state; vm.runInContext('render(sample)', context); }};
}

// All text under a node, depth first.
function text(node) {
  if (typeof node !== 'object') return String(node);
  return [node.textContent, ...node.children.map(text)].filter(Boolean).join(' ');
}

function find(node, className) { return node.querySelector(`.${className}`); }

function state() {
  return {status: 'thinking', running: true, idle: false, game_state: {}, model: 'sample', output: 'sample',
    tasks: [{id: 1, text: 'Explore', progress: null, attempts: 0}],
    playing: {id: 1, text: 'Explore'}, pending: [], memory: '', reset_count: 0, actions: ['A'],
    actor: {id: 1, text: 'Explore', attempt: 1, guidance: 'The exit is north.', progress: null, notes: []},
    history: turns(1)};
}

function turn(id) {
  return {id, event: 'action', attempt: 1, source: 'actor', turn: id, task: 'Explore',
    screenshot: `frames/${String(id).padStart(6, '0')}.png`, model_ms: 1200, reasoning: '<b>Reasoning stays plain text</b>',
    note: '', action: {type: 'press', button: 'A'}, tick_before: 20, sent: true};
}

// Actor turns, newest first as the server sends them.
function turns(count, start = 0) {
  return Array.from({length: count}, (_, i) => turn(start + i + 1)).reverse();
}

function entries(nodes) { return nodes['feed-entries'].children; }

function key(node, key) { node.handlers.keydown({key, preventDefault() {}}); }

test('tabs support keyboard navigation and the feed keeps its reading position', () => {
  const {nodes, focused, render} = page();
  render({...state(), history: turns(10)});
  nodes['feed'].scrollTop = 250;
  nodes['feed'].handlers.scroll();
  nodes['memory-tab'].handlers.click();
  assert.equal(nodes['feed-view'].hidden, true);
  assert.equal(nodes['memory-view'].hidden, false);
  key(nodes['memory-tab'], 'ArrowRight');
  assert.equal(nodes['feed-view'].hidden, false);
  assert.equal(nodes['feed'].scrollTop, 250);
  assert.equal(focused(), nodes['feed-tab']);
  key(nodes['feed-tab'], 'End');
  assert.equal(focused(), nodes['memory-tab']);
  key(nodes['memory-tab'], 'Home');
  assert.equal(focused(), nodes['feed-tab']);
});

test('entries append chronologically without replacing earlier ones or open disclosures', () => {
  const {nodes, render} = page();
  render({...state(), history: turns(3)});
  const first = entries(nodes)[0];
  assert.deepEqual(entries(nodes).map(node => node.dataset.id), ['1', '2', '3']);
  assert.equal(find(first, 'prose').textContent, turn(1).reasoning);
  first.children.at(-1).open = true;
  render({...state(), history: turns(4)});
  assert.equal(entries(nodes).length, 4);
  assert.equal(entries(nodes)[0], first);
  assert.equal(first.children.at(-1).open, true);
});

test('the feed follows new entries only at the bottom and offers a jump back', () => {
  const {nodes, render, focused} = page();
  const feed = nodes['feed'];
  render({...state(), history: turns(10)});
  assert.equal(feed.scrollTop, 800);
  render({...state(), history: turns(11)});
  assert.equal(feed.scrollTop, 900);
  feed.scrollTop = 200;
  feed.handlers.scroll();
  render({...state(), history: turns(12)});
  assert.equal(feed.scrollTop, 200);
  assert.equal(nodes['latest-button'].hidden, false);
  nodes['latest-button'].handlers.click();
  assert.equal(feed.scrollTop, 1000);
  assert.equal(nodes['latest-button'].hidden, true);
  assert.equal(focused(), feed);
});

test('trimming old entries preserves the reader position, also while another tab is open', () => {
  for (const away of [false, true]) {
    const {nodes, render} = page();
    const feed = nodes['feed'];
    render({...state(), history: turns(50)});
    const kept = entries(nodes)[3];
    feed.scrollTop = 350;
    feed.handlers.scroll();
    if (away) nodes['tasks-tab'].handlers.click();
    render({...state(), history: turns(50, 1)});
    if (away) nodes['feed-tab'].handlers.click();
    assert.equal(entries(nodes).length, 50);
    assert.equal(entries(nodes)[0].dataset.id, '2');
    assert.equal(entries(nodes)[2], kept);
    assert.equal(feed.scrollTop, 250);
    assert.equal(nodes['latest-button'].hidden, false);
  }
});

test('new entries while another tab is open follow the latest on return', () => {
  const {nodes, render} = page();
  render({...state(), history: turns(10)});
  nodes['tasks-tab'].handlers.click();
  render({...state(), history: turns(15)});
  nodes['feed-tab'].handlers.click();
  assert.equal(nodes['feed'].scrollTop, 1300);
});

test('a reset clears the feed and accepts fresh entries with reused ids', () => {
  const {nodes, render} = page();
  render({...state(), history: turns(10)});
  render({...state(), reset_count: 1, status: 'paused', history: [], actor: {}, playing: null});
  assert.equal(entries(nodes).length, 0);
  assert.equal(nodes['feed-empty'].hidden, false);
  assert.equal(nodes['feed'].scrollTop, 0);
  assert.equal(nodes['latest-button'].hidden, true);
  assert.equal(nodes['actor-heading'].textContent, 'No task yet');
  render({...state(), reset_count: 1});
  assert.equal(entries(nodes).length, 1);
});

test('a disconnected server clears the working row and keeps polling', async () => {
  const {nodes, context, render} = page();
  render(state());
  assert.equal(nodes['working'].hidden, false);
  let scheduled = false;
  context.fetch = async () => { throw new Error('offline'); };
  context.setTimeout = () => { scheduled = true; };
  await vm.runInContext('poll()', context);
  assert.equal(nodes['status-text'].textContent, 'Disconnected from the live server');
  assert.equal(nodes['working'].hidden, true);
  assert.equal(scheduled, true);
});

test('actor turns show their turn number, action, reasoning, note and screen', () => {
  const {nodes, render} = page();
  const stop = {...turn(2), id: 7, event: 'stop', outcome: 'stuck', reasoning: 'The exit is blocked.',
                note: 'Wall to the east.'};
  delete stop.action;
  const unsent = {...turn(3), id: 8, sent: false};
  const failed = {...turn(4), id: 9, event: 'model_error', error: 'RuntimeError: down'};
  render({...state(), history: [failed, unsent, stop, ...turns(1)]});
  const [, stopped, notSent, error] = entries(nodes);
  assert.equal(find(stopped, 'turn-number').textContent, 'Turn 2');
  assert.equal(find(stopped, 'press').textContent, 'Stop · stuck');
  assert.equal(find(stopped, 'time').textContent, '1.2 s');
  assert.equal(find(stopped, 'prose').textContent, 'The exit is blocked.');
  const more = stopped.children.at(-1);
  assert.equal(more.children[0].textContent, 'Note and screen');
  assert.equal(more.children[1].textContent, 'Wall to the east.');
  assert.equal(more.children[2].src, '/api/observation/000002');
  assert.equal(find(notSent, 'press').textContent, '▶ A · not sent');
  assert.equal(find(error, 'error-text').textContent, 'RuntimeError: down');
});

test('manual presses show as the operator\'s', () => {
  const {nodes, render} = page();
  render({...state(), history: [{id: 1, event: 'action', attempt: null, source: 'manual',
    screenshot: 'frames/000004.png', action: {type: 'wait'}, tick_before: 9, sent: true}]});
  const [manual] = entries(nodes);
  assert.equal(manual.className, 'turn operator');
  assert.equal(text(find(manual, 'turn-head')), 'You pressed WAIT');
});

test('attempts, orchestrator choices and reviews appear between the turns', () => {
  const {nodes, render} = page();
  const history = [
    {id: 1, event: 'orchestrator', attempt: null, call: 1, error: null,
     choice: {reasoning: 'Start here.', next: 1, new: null, guidance: 'Go north.', task: 'Explore'}},
    {id: 2, event: 'attempt_start', attempt: 4, task: 'Explore'},
    {...turn(1), id: 3},
    {id: 4, event: 'attempt_end', attempt: 4, ended: 'stop', outcome: 'complete', actions: 12, limit: 30,
     screenshot: 'frames/000001.png'},
    {id: 5, event: 'review', attempt: 4, task: 'Explore', error: null, progress: 'Found the exit.',
     learned: ['The exit is north.', 'Stairs lead down.']},
    {id: 6, event: 'orchestrator', attempt: null, call: 2, error: null,
     choice: {reasoning: 'Add one.', next: 'new', new: 'Talk to Granbull', guidance: ''}},
    {id: 7, event: 'orchestrator', attempt: null, call: 3, error: null,
     choice: {reasoning: 'Done.', next: null, new: null, guidance: ''}},
    {id: 8, event: 'orchestrator', attempt: null, call: 4, error: 'InvalidAnswer: cut off', choice: null},
    {id: 9, event: 'review', attempt: 5, task: 'Explore', error: 'TimeoutError: slow', progress: null, learned: null}];
  render({...state(), history: history.reverse()});
  const [choice, start, , end, review, added, ended, failed, failedReview] = entries(nodes);
  assert.equal(find(choice, 'chosen').textContent, '▶ Task 1 · Explore');
  assert.equal(text(find(choice, 'window-head')), 'Orchestrator Call 1');
  assert.equal(choice.children.at(-1).children[0].textContent, 'Guidance for the actor');
  assert.equal(text(start), 'Attempt 4 · Explore');
  assert.equal(text(end), 'Attempt 4 stopped as complete · 12/30 actions');
  assert.equal(find(review, 'prose').textContent, 'Found the exit.');
  assert.equal(review.children.at(-1).children[0].textContent, '2 learned lines');
  assert.equal(find(added, 'chosen').textContent, '+ New task · Talk to Granbull');
  assert.equal(find(ended, 'chosen').textContent, '■ End: nothing left to play');
  assert.equal(find(failed, 'error-text').textContent, 'The call failed: InvalidAnswer: cut off');
  assert.equal(find(failedReview, 'error-text').textContent, 'The review failed: TimeoutError: slow');
});

test('a reconcile shows how memory changed and opens the memory', () => {
  const {nodes, render, focused} = page();
  const reconcile = {id: 1, event: 'reconcile', attempt: 4, learned: ['East.'], error: null, added: 1, removed: 1,
    diff: [[[' ', '## Square'], ['-', '- Shop west'], ['+', '- Shop east']], [[' ', '- B'], ['+', '- C']]]};
  const unchanged = {...reconcile, id: 2, added: 0, removed: 0, diff: []};
  const failed = {...reconcile, id: 3, error: 'TimeoutError: busy', added: 1, removed: 0, diff: [[['+', '- (attempt 4) East.']]]};
  render({...state(), history: [failed, unchanged, reconcile]});
  const [changed, same, fallback] = entries(nodes);
  assert.equal(text(find(changed, 'window-head')), 'Reconcile Attempt 4 +1 −1');
  const diff = find(changed, 'diff');
  assert.deepEqual(diff.children.map(line => line.textContent),
    ['  ## Square', '− - Shop west', '+ - Shop east', '⋯', '  - B', '+ - C']);
  assert.deepEqual(diff.children.map(line => line.className),
    ['diff-line same', 'diff-line del', 'diff-line add', 'diff-gap', 'diff-line same', 'diff-line add']);
  assert.equal(diff.parent.open, true);
  assert.equal(find(same, 'prose').textContent, 'Memory unchanged by 1 learned line.');
  assert.equal(find(same, 'diff'), null);
  assert.equal(find(fallback, 'error-text').textContent,
    'Reconcile failed: TimeoutError: busy. Kept 1 learned line under Unreconciled lines.');
  find(changed, 'actions-row').children[0].handlers.click();
  assert.equal(nodes['memory-view'].hidden, false);
  assert.equal(focused(), nodes['memory-tab']);
});

test('the working row says which role is busy', () => {
  const {nodes, render} = page();
  for (const [status, speaker, words] of [
      ['thinking', 'Actor', 'Choosing an action…'], ['choosing', 'Orchestrator', 'Choosing the next task…'],
      ['reviewing', 'Review', 'Reviewing attempt 1…'],
      ['reconciling', 'Reconcile', 'Merging what the review learned into memory…']]) {
    render({...state(), status});
    assert.equal(nodes['working'].hidden, false);
    assert.equal(nodes['working-speaker'].textContent, speaker);
    assert.equal(nodes['working-text'].textContent, words);
    assert.equal(nodes['run-button'].textContent, 'Pause');
  }
  render({...state(), status: 'reviewing', running: false});
  assert.equal(nodes['run-button'].textContent, 'Pausing…');
  render({...state(), status: 'paused', running: false});
  assert.equal(nodes['working'].hidden, true);
  assert.equal(nodes['run-button'].textContent, 'Resume');
});

test('the actor panel shows the task with its guidance, progress and notes', () => {
  const {nodes, render} = page();
  render(state());
  assert.equal(nodes['actor-heading'].textContent, 'Playing: task 1 · attempt 1');
  assert.equal(nodes['actor-task'].textContent, 'Explore');
  assert.equal(nodes['actor-guidance'].textContent, 'The exit is north.');
  assert.equal(nodes['actor-progress'].textContent, 'No review of this task yet.');
  assert.equal(nodes['notes-count'].textContent, 'none');
  nodes['notes-details'].open = true;
  render({...state(), actor: {...state().actor, notes: ['Door east.', 'Key found.'], progress: 'Half done.'}});
  assert.equal(nodes['notes-details'].open, true);
  assert.deepEqual(nodes['actor-notes'].children.map(note => note.textContent), ['Door east.', 'Key found.']);
  assert.equal(nodes['notes-count'].textContent, '2');
  assert.equal(nodes['actor-progress'].textContent, 'Half done.');
  render({...state(), playing: null, status: 'idle'});
  assert.equal(nodes['actor-heading'].textContent, 'Last played: task 1 · attempt 1');
  render({...state(), playing: null, status: 'idle', actor: {...state().actor, id: 2, attempt: null}});
  assert.equal(nodes['actor-heading'].textContent, 'Chosen: task 2');
});

function answering(context) {
  const sent = [];
  context.fetch = async (url, options) => {
    sent.push(JSON.parse(options.body));
    return {ok: true, json: async () => context.sample};
  };
  return sent;
}

test('the tasks tab lists every task and gives, edits and removes them', async () => {
  const {nodes, context, render} = page();
  const sent = answering(context);
  const tasks = [state().tasks[0], {id: 2, text: 'Buy a berry', progress: 'Money is 0.', attempts: 3}];
  render({...state(), tasks});
  const rows = nodes['task-list'].children;
  assert.equal(rows.length, 2);
  assert.equal(rows[0].className, 'task-row playing');
  assert.equal(find(rows[0], 'task-meta').textContent, '0 attempts');
  assert.equal(find(rows[1], 'task-meta').textContent, '3 attempts');
  assert.equal(find(rows[1], 'task-progress').textContent, 'Money is 0.');
  assert.equal(nodes['tasks-count'].textContent, '2');

  nodes['new-task'].value = 'Talk to Granbull';
  await nodes['add-form'].handlers.submit({preventDefault() {}});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(sent.at(-1), {command: 'give', text: 'Talk to Granbull'});
  assert.equal(nodes['new-task'].value, '');

  find(rows[1], 'task-buttons').children[1].handlers.click();
  assert.deepEqual(sent.at(-1), {command: 'remove', id: 2, list: 0});
  await new Promise(resolve => setImmediate(resolve));

  find(rows[1], 'task-buttons').children[0].handlers.click();
  const form = find(rows[1], 'task-edit');
  form.children[0].value = 'Buy an Oran Berry';
  render({...state(), tasks: [...tasks, {...tasks[1], id: 3, text: 'Other'}]});
  assert.equal(nodes['task-list'].children.length, 2);  // an edit in progress keeps the list
  await form.handlers.submit({preventDefault() {}});
  assert.deepEqual(sent.at(-1), {command: 'edit', id: 2, list: 0, text: 'Buy an Oran Berry'});
  assert.equal(nodes['task-list'].children.length, 3);
});

test('long progress stays expanded across updates of the list', () => {
  const {nodes, render} = page();
  const long = {id: 2, text: 'Buy a berry', progress: 'Searched. '.repeat(40), attempts: 2};
  render({...state(), tasks: [long]});
  const toggle = find(nodes['task-list'].children[0], 'link');
  assert.equal(find(nodes['task-list'].children[0], 'task-progress').classList.contains('clamped'), true);
  toggle.handlers.click();
  render({...state(), tasks: [{...long, attempts: 3}]});
  const row = nodes['task-list'].children[0];
  assert.equal(find(row, 'task-progress').classList.contains('clamped'), false);
  assert.equal(find(row, 'link').textContent, 'Show less');
});

test('the tasks tab shows waiting changes', () => {
  const {nodes, render} = page();
  render({...state(), pending: ['edit task 1: Leave (after its attempt)']});
  assert.equal(nodes['pending'].hidden, false);
  assert.equal(nodes['pending-list'].children[0].textContent, 'edit task 1: Leave (after its attempt)');
});

test('replacing the list closes an edit in progress', () => {
  const {nodes, render} = page();
  render(state());
  find(nodes['task-list'].children[0], 'task-buttons').children[0].handlers.click();
  render({...state(), reset_count: 1, tasks: [], playing: null});
  assert.equal(nodes['task-list'].children[0].textContent,
    'No tasks yet. Give one above; the orchestrator chooses which to play.');
});

test('memory renders headings and text as text, and marks unreconciled lines', () => {
  const {nodes, render} = page();
  render(state());
  assert.match(nodes['memory'].children[0].textContent, /^Memory is empty/);
  const memory = '## Square\n- <b>Shop</b> east (attempt 2)\n\n## Unreconciled lines\n- (attempt 3) Locked.';
  render({...state(), memory});
  const [square, unreconciled] = nodes['memory'].children;
  assert.equal(square.children[0].tag, 'h4');
  assert.equal(square.children[0].textContent, 'Square');
  assert.equal(square.children[1].textContent, '- <b>Shop</b> east (attempt 2)');
  assert.equal(unreconciled.className, 'section unreconciled');
  const shown = nodes['memory'].children;
  render({...state(), memory});
  assert.equal(nodes['memory'].children, shown);  // unchanged memory keeps the reading position
});
