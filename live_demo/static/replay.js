// Playback layer for scripts/present_demo.py. The original dashboard paints the
// prefix of the recording received by the chosen time. Each movie runs at 1×.
async function replayPoster() {
  const el = (id) => document.getElementById(id);
  const { events } = await (await fetch('/api/events')).json();
  const start = events[0], end = events[events.length - 1];
  const duration = end.rx - start.rx;
  const firstVideo = events.find(e => e.type === 'video');
  const trained = events.find(e => e.name === 'gate' && e.phase === 'start');
  const deployed = events.find(e => e.type === 'deployed');
  const lastGate = events.filter(e => e.name === 'gate' && e.phase === 'end').pop();
  const chapters = [
    ['Practice', firstVideo], ['Training', trained], ['Deployment', deployed], ['Final gate', end]
  ];
  document.querySelector('.mast-title').insertAdjacentHTML('beforeend',
    '<p class="lede"><b>Recorded rehearsal · Dec 3</b> &nbsp; LIBERO Object1 · PEAR → SmolVLM2-2.2B · clips play at 1×</p>');
  document.querySelector('.mast').insertAdjacentHTML('afterend',
    '<nav id="replay" aria-label="Recorded timeline">' +
    '<button id="toggle" title="Control the session timeline">Pause</button>' +
    '<select id="speed" aria-label="Timeline speed">' +
    '<option value="1">1×</option><option value="10">10×</option>' +
    '<option value="60" selected>60×</option><option value="120">120×</option></select>' +
    '<input type="range" id="seek" aria-label="Session time" min="0" step="any">' +
    '<span id="duration"></span></nav>');
  document.querySelector('.p-success .ph').insertAdjacentHTML('afterend',
    '<p class="sub" id="score-detail"></p>');
  document.querySelector('.p-video h2').textContent = 'Robot rollouts · different starts';
  const slider = el('seek'), toggle = el('toggle'), player = el('player');
  slider.max = duration;
  el('duration').textContent = clock(duration);
  S.once = true;
  S.epoch = start.run_id;

  let playing = true, position = firstVideo.rx - start.rx, lastTick = performance.now();
  function seek(seconds, resume) {
    position = Math.min(seconds, duration);
    playing = resume && position < duration;
    toggle.textContent = playing ? 'Pause' : position === duration ? 'Replay' : 'Play';
    slider.value = position;
    slider.setAttribute('aria-valuetext', clock(position));
    // rx is ordered by the collector, even when GPU clocks disagree.
    const next = events.findIndex(e => e.rx - start.rx > position);
    S.events = events.slice(0, next === -1 ? events.length : next);
    const seq = S.events[S.events.length - 1].seq;
    let detail = 'Combined score across 20 gate and 20 report episodes.';
    if (seq >= deployed.seq) {
      detail = 'Gate ' + deployed.val.join('/') + ' · Report ' + deployed.report.join('/');
    }
    if (seq >= lastGate.seq && !lastGate.deployed) {
      const scores = lastGate.results.map(r => r.succ + '/' + r.n);
      detail += ' · Final gate rejected ' + scores.join(' and ') + '.';
    }
    el('score-detail').textContent = detail;
    if (!resume || S.events.length < S.lastSeq) {
      S.selected = null;
      S.pinnedAt = -Infinity;
      S.videoKey = '';
      if (position < firstVideo.rx - start.rx && player.dataset.url) {
        delete player.dataset.url;
        player.removeAttribute('src');
        player.load();
      }
    }
    S.lastSeq = S.events.length;
    S.dirty = true;
    lastTick = performance.now();
  }
  for (const [label, event] of chapters) {
    const button = document.createElement('button');
    button.textContent = label;
    button.onclick = () => seek(event.rx - start.rx, false);
    el('replay').append(button);
  }
  slider.oninput = () => seek(+slider.value, false);
  toggle.onclick = () => {
    if (playing) {
      playing = false;
      toggle.textContent = 'Play';
    } else {
      seek(position === duration ? 0 : position, true);
    }
  };
  seek(position, true);
  requestAnimationFrame(paint);
  setInterval(() => {
    if (playing) seek(position + (performance.now() - lastTick) * Number(el('speed').value) / 1000, true);
  }, 100);
}
replayPoster().catch(err => {
  document.getElementById('now').textContent = 'Could not load recording. ' + err.message;
});
