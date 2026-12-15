// Exercise the live page with Node's built-in runner: node --test tests/live_ui.test.cjs.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {test} = require('node:test');

const html = fs.readFileSync(`${__dirname}/../nima/static/live.html`, 'utf8');

function page() {
  let focused;
  class Element {
    constructor(attrs = {}) {
      this.attrs = attrs;
      this.hidden = 'hidden' in attrs;
      this.textContent = '';
      this.children = [];
      this.handlers = {};
      this.style = {};
      this.dataset = {};
      this.value = '';
      this.position = 0;
      this.clientHeight = 200;
      this.classes = new Set();
      const classes = this.classes;
      this.classList = {toggle(name, on) { if (on) classes.add(name); else classes.delete(name); },
                        contains: name => classes.has(name)};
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
    getBoundingClientRect() { return {height: nodes['live-view'].hidden ? 0 : 100}; }
    get scrollHeight() { return this.attrs.id === 'turn-feed' ? nodes['turn-messages'].children.length * 100 : 0; }
    get scrollTop() { return this.attrs.id === 'turn-feed' && nodes['live-view'].hidden ? 0 : this.position; }
    set scrollTop(value) { if (this.attrs.id === 'turn-feed' && nodes['live-view'].hidden) return; this.position = this.attrs.id === 'turn-feed' ? Math.max(0, Math.min(value, this.scrollHeight - this.clientHeight)) : value; }
    replaceChildren(...nodes) {
      this.children = nodes;
      for (const node of nodes) if (typeof node === 'object') node.parent = this;
    }
    get childElementCount() { return this.children.length; }
    focus() { focused = this; }
    contains(node) { return this.children.includes(node); }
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
    createElement: () => new Element()
  }, setTimeout() {}, fetch: () => new Promise(() => {})});
  vm.runInContext(html.split('<script>')[1].split('</script>')[0], context);
  return {nodes, context, focused: () => focused,
    render(state) { context.sample = state; vm.runInContext('render(sample)', context); }};
}

function state() {
  return {status: 'thinking', running: true, idle: false, game_state: {}, model: 'sample', output: 'sample',
    tasks: [{id: 1, text: 'Explore', progress: null, attempts: 0}],
    playing: {id: 1, text: 'Explore'}, pending: [],
    orchestrator: {reasoning: 'Play task 1.', guidance: 'The exit is north.', next: 1},
    actions: ['A'], learned: [], reset_count: 0,
    history: [{id: 1, event: 'action', screenshot: 'frames/000000.png', index: 0, action_number: 1, action: {type: 'press', button: 'A'}, source: 'actor',
      reasoning: '<b>Reasoning stays plain text</b>', task: 'Explore', model_ms: 10, tick_before: 20}]};
}

function key(node, key) { node.handlers.keydown({key, preventDefault() {}}); }

test('turns and learned lines support keyboard navigation and retain reading position', () => {
  const {nodes, focused, render} = page();
  render({...state(), history: actions(10)});
  nodes['turn-feed'].scrollTop = 250;
  nodes['turn-feed'].handlers.scroll();
  nodes['learned-tab'].handlers.click();
  assert.equal(nodes['live-view'].hidden, true);
  assert.equal(nodes['learned-view'].hidden, false);
  key(nodes['learned-tab'], 'ArrowRight');
  assert.equal(nodes['live-view'].hidden, false);
  assert.equal(nodes['turn-feed'].scrollTop, 250);
  assert.equal(focused(), nodes['live-tab']);
  key(nodes['live-tab'], 'End');
  assert.equal(focused(), nodes['learned-tab']);
  key(nodes['learned-tab'], 'Home');
  assert.equal(focused(), nodes['live-tab']);
  assert.equal(nodes['history-tab'], undefined);
});

function actions(count, start = 0) {
  return Array.from({length: count}, (_, i) => ({...state().history[0], index: start + i, id: start + i + 1,
    action_number: start + i + 1})).reverse();
}

test('turns append chronologically without replacing messages or open observations', () => {
  const {nodes, render} = page();
  render({...state(), history: actions(3)});
  const first = nodes['turn-messages'].children[0];
  assert.deepEqual(nodes['turn-messages'].children.map(node => node.dataset.id), ['1', '2', '3']);
  assert.equal(first.children[3].textContent, state().history[0].reasoning);
  first.children[4].open = true;
  render({...state(), history: actions(4)});
  assert.equal(nodes['turn-messages'].children.length, 4);
  assert.equal(nodes['turn-messages'].children[0], first);
  assert.equal(first.children[4].open, true);
  render({...state(), history: actions(4)});
  assert.equal(nodes['turn-messages'].children.length, 4);
});

test('the feed follows new turns only at the bottom and offers a jump back', () => {
  const {nodes, render, focused} = page();
  const feed = nodes['turn-feed'];
  render({...state(), history: actions(10)});
  assert.equal(feed.scrollTop, 800);
  render({...state(), history: actions(11)});
  assert.equal(feed.scrollTop, 900);
  feed.scrollTop = 200;
  feed.handlers.scroll();
  render({...state(), history: actions(12)});
  assert.equal(feed.scrollTop, 200);
  assert.equal(nodes['latest-button'].hidden, false);
  nodes['latest-button'].handlers.click();
  assert.equal(feed.scrollTop, 1000);
  assert.equal(nodes['latest-button'].hidden, true);
  assert.equal(focused(), feed);
});

test('trimming old messages preserves the reader position within surviving turns', () => {
  const {nodes, render} = page();
  const feed = nodes['turn-feed'];
  render({...state(), history: actions(50)});
  const kept = nodes['turn-messages'].children[3];
  feed.scrollTop = 350;
  feed.handlers.scroll();
  render({...state(), history: actions(50, 1)});
  assert.equal(nodes['turn-messages'].children.length, 50);
  assert.equal(nodes['turn-messages'].children[0].dataset.id, '2');
  assert.equal(nodes['turn-messages'].children.at(-1).dataset.id, '51');
  assert.equal(nodes['turn-messages'].children[2], kept);
  assert.equal(feed.scrollTop, 250);
});

test('new turns while viewing learned lines follow the latest when returning to the feed', () => {
  const {nodes, render} = page();
  render({...state(), history: actions(10)});
  nodes['learned-tab'].handlers.click();
  render({...state(), history: actions(15)});
  nodes['live-tab'].handlers.click();
  assert.equal(nodes['turn-feed'].scrollTop, 1300);
});

test('reset clears the feed and accepts fresh turns', () => {
  const {nodes, render} = page();
  render({...state(), history: actions(10)});
  render({...state(), reset_count: 1, status: 'paused', history: []});
  assert.equal(nodes['turn-messages'].children.length, 0);
  assert.equal(nodes['feed-empty'].hidden, false);
  assert.equal(nodes['turn-feed'].scrollTop, 0);
  assert.equal(nodes['latest-button'].hidden, true);
  render({...state(), reset_count: 1});
  assert.equal(nodes['turn-messages'].children.length, 1);
});

test('a disconnected server clears busy indicators and keeps polling', async () => {
  const {nodes, context, render} = page();
  render(state());
  let scheduled = false;
  context.fetch = async () => { throw new Error('offline'); };
  context.setTimeout = () => { scheduled = true; };
  await vm.runInContext('poll()', context);
  assert.equal(nodes['status-text'].textContent, 'Disconnected');
  assert.equal(nodes['thinking-line'].hidden, true);
  assert.equal(nodes['screen-activity'].hidden, true);
  assert.equal(scheduled, true);
});


test('trimming while Learned is open preserves the same surviving message on return', () => {
  const {nodes, render} = page();
  const feed = nodes['turn-feed'];
  render({...state(), history: actions(50)});
  const kept = nodes['turn-messages'].children[3];
  feed.scrollTop = 350;
  feed.handlers.scroll();
  nodes['learned-tab'].handlers.click();
  render({...state(), history: actions(50, 1)});
  assert.equal(nodes['turn-messages'].children[0].dataset.id, '1');
  nodes['live-tab'].handlers.click();
  assert.equal(nodes['turn-messages'].children[2], kept);
  assert.equal(feed.scrollTop, 250);
  assert.equal(nodes['latest-button'].hidden, false);
});

test('Stop turns append with their outcome, reasoning, and original observation', () => {
  const {nodes, render} = page();
  const stop = {event: 'stop', id: 2, outcome: 'stuck', reasoning: 'The exit is blocked.',
    source: 'actor', task: 'Explore', model_ms: 50, screenshot: 'frames/000007.png'};
  render(state());
  const first = nodes['turn-messages'].children[0];
  render({...state(), history: [stop, ...state().history]});
  const message = nodes['turn-messages'].children[1];
  assert.equal(nodes['turn-messages'].children[0], first);
  assert.equal(message.children[0].children[0].textContent, 'Turn #2');
  assert.equal(message.children[2].children[1].textContent, 'STOP · STUCK');
  assert.equal(message.children[3].textContent, 'The exit is blocked.');
  assert.equal(message.children[4].children[1].src, '/api/observation/000007');
});


function answering(context) {
  const sent = [];
  context.fetch = async (url, options) => {
    sent.push(JSON.parse(options.body));
    return {ok: true, json: async () => context.sample};
  };
  return sent;
}

test('the controls show the task being played and its guidance, not an editor', () => {
  const {nodes, render} = page();
  render(state());
  assert.equal(nodes['current-task'].textContent, 'Task 1: Explore');
  assert.equal(nodes['guidance'].textContent, 'The exit is north.');
  assert.equal(nodes['guidance'].hidden, false);
  render({...state(), playing: null, status: 'idle', running: true});
  assert.equal(nodes['current-task'].textContent, 'No task being played');
  assert.equal(nodes['guidance'].hidden, true);
  assert.equal(nodes['task'], undefined);
});

test('the tasks tab lists every task and gives, edits and removes them', async () => {
  const {nodes, context, render} = page();
  const sent = answering(context);
  const tasks = [state().tasks[0],
    {id: 2, text: 'Buy a berry', progress: 'Money is 0.', attempts: 3}];
  render({...state(), tasks});
  const rows = nodes['task-list'].children;
  assert.equal(rows.length, 2);
  assert.equal(rows[0].className, 'task-row playing');
  assert.equal(rows[0].children[1].textContent, '0 attempts');
  assert.equal(rows[1].children[1].textContent, '3 attempts · Money is 0.');
  assert.equal(nodes['tasks-count'].textContent, '2');

  nodes['new-task'].value = 'Talk to Granbull';
  await nodes['add-form'].handlers.submit({preventDefault() {}});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(sent.at(-1), {command: 'give', text: 'Talk to Granbull'});
  assert.equal(nodes['new-task'].value, '');

  rows[1].children[2].children[1].handlers.click();
  assert.deepEqual(sent.at(-1), {command: 'remove', id: 2, list: 0});
  await new Promise(resolve => setImmediate(resolve));

  rows[1].children[2].children[0].handlers.click();
  const form = rows[1].children[2];
  form.children[0].value = 'Buy an Oran Berry';
  render({...state(), tasks: [...tasks, {...tasks[1], id: 3, text: 'Other'}]});
  assert.equal(nodes['task-list'].children.length, 2);  // an edit in progress keeps the list
  await form.handlers.submit({preventDefault() {}});
  assert.deepEqual(sent.at(-1), {command: 'edit', id: 2, list: 0, text: 'Buy an Oran Berry'});
  assert.equal(nodes['task-list'].children.length, 3);
});

test('the tasks tab shows waiting changes and the orchestrator\'s last choice', () => {
  const {nodes, render} = page();
  render({...state(), pending: ['edit task 1: Leave (after its attempt)']});
  assert.equal(nodes['pending'].hidden, false);
  assert.equal(nodes['pending-list'].children[0].textContent, 'edit task 1: Leave (after its attempt)');
  assert.equal(nodes['orchestrator'].children[0].textContent, 'Play task 1.');
  assert.equal(nodes['orchestrator'].children[1].textContent, 'Next: task 1');
  render({...state(), orchestrator: {...state().orchestrator, next: {text: 'Find exit'}}});
  assert.equal(nodes['orchestrator'].children[1].textContent, 'Next: new task · Find exit');
  render({...state(), orchestrator: {...state().orchestrator, next: null}});
  assert.equal(nodes['orchestrator'].children[1].textContent, 'Next: end');
});


test('replacing the list closes an edit in progress', () => {
  const {nodes, render} = page();
  render(state());
  nodes['task-list'].children[0].children[2].children[0].handlers.click();
  render({...state(), reset_count: 1, tasks: [], playing: null});
  assert.equal(nodes['task-list'].children[0].textContent,
    'No tasks yet. Give one above; the orchestrator chooses which to play.');
});
