// Exercise the real tab client with fake capture/browser endpoints, no browser.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = fs.readFileSync(path.join(__dirname,
  "../src/imageguard/ui/widgets/meeting_tab_page.py"), "utf8").split('SCRIPT = r"""')[1].split('"""')[0];

function setup(surface) {
  const ui = {start: {}, stop: {}, status: {}};
  const posts = [], options = [], frames = [];
  let wake, finish;
  const track = {
    getSettings: () => ({displaySurface: surface}),
    stop() {this.stopped = true}
  };
  const reader = {
    read() {return new Promise(resolve => {wake = resolve})},
    cancel() {wake?.({done:true}); return Promise.resolve()}
  };
  const context = {
    location: {hash: "#session"}, history: {replaceState() {}},
    performance: {now: () => frames.length * 1000},
    document: {hidden: true, getElementById: key => ui[key]},
    navigator: {mediaDevices: {getDisplayMedia: async opts => {
      options.push(opts);
      return {getTracks: () => [track], getVideoTracks: () => [track]};
    }}},
    MediaStreamTrackProcessor: class {
      constructor(conf) {
        assert.equal(conf.track, track);
        this.readable = {getReader: () => reader};
      }
    },
    OffscreenCanvas: class {
      getContext() {return {drawImage: f => frames.push(f)}}
      async convertToBlob(opts) {return opts.type}
    },
    addEventListener() {},
    async fetch(url, opts) {
      assert.equal(opts.headers["X-Session"], "session");
      posts.push(url);
      if (url === "/watch") {
        const status = await new Promise(resolve => {finish = resolve});
        return {ok: true, status};
      }
      return {ok: true};
    }
  };
  context.window = context;
  vm.runInNewContext(source, context);
  return {ui, posts, options, track, frames, stopDesktop: () => finish(204),
    renew: () => finish(202),
    send: () => wake({value: {displayWidth: 1280, displayHeight: 720,
      close() {this.closed = true}}})};
}
const tick = () => new Promise(resolve => setImmediate(resolve));
for (const surface of ["monitor", "window", undefined]) {
  test("reject " + surface, async () => {
    const s = setup(surface);
    await s.ui.start.onclick();
    assert.equal(s.track.stopped, true);
    assert.deepEqual(s.posts, []);
  });
}
test("hidden page still sends new frames from the selected track, desktop stop releases it", async () => {
  const s = setup("browser");
  const run = s.ui.start.onclick();
  await tick();
  assert.equal(s.options[0].audio, false);
  assert.equal(s.options[0].surfaceSwitching, "exclude");
  s.send();
  await tick();
  s.send();
  await tick();
  assert.equal(s.frames.length, 2);
  assert(s.frames.every(f => f.closed));
  assert.deepEqual(s.posts, ["/start", "/watch", "/frame", "/frame"]);
  s.renew();
  await tick();
  assert.equal(s.posts.at(-1), "/watch");
  assert(!s.track.stopped);
  s.stopDesktop();
  await run;
  assert(s.track.stopped);
  assert.equal(s.posts.at(-1), "/stop");
});
