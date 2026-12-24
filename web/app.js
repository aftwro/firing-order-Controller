(() => {
  const $ = id => document.getElementById(id);
  const select = $('engineSelect');
  let M = null;
  let current = 0, count = 0, redline = 8000, peakG = 0;
  let autoDrive = false, autoGear = false, traction = true;
  let audioCtx = null, processor = null, audioOn = false;
  let lastAudioFill = 0;
  let gpsOn = false, gpsWatch = null, gpsSpeed = 0, gpsLast = null;
  let noteTimer = 0;

  const held = { gas: false, brake: false, clutch: false };
  const keys = { w: false, s: false, v: false, b: false };
  const pad = { gas: 0, brake: 0, clutch: 0 };
  let padConnected = false, padPrev = [];

  function note(msg, ms = 3500) {
    const el = $('note');
    el.textContent = msg;
    clearTimeout(noteTimer);
    if (ms > 0) noteTimer = setTimeout(() => { if (el.textContent === msg) el.textContent = ''; }, ms);
  }

  function syncPedals() {
    if (!M) return;
    const gas = Math.max(held.gas || keys.w || keys.b ? 1 : 0, pad.gas);
    const brake = Math.max(held.brake || keys.s || keys.b ? 1 : 0, pad.brake);
    const clutch = Math.max(held.clutch || keys.v ? 1 : 0, pad.clutch);
    M._fo_set_pedals(gas, brake, clutch);
    $('gas').classList.toggle('active', gas > 0.02);
    $('brake').classList.toggle('active', brake > 0.02);
    $('clutch').classList.toggle('active', clutch > 0.02);
  }

  // Standard mapping (Xbox layout; DualShock/DualSense through the browser's mapping).
  // RT/LT analog gas/brake, left stick down clutch, RB/LB gears, B/X/Y switches, Start ignition,
  // D-pad left/right engine, D-pad up/down volume.
  function pollGamepad() {
    if (!navigator.getGamepads) return;
    let gp = null;
    try { gp = Array.from(navigator.getGamepads()).find(p => p && p.connected); } catch (_) {}
    if (!gp) {
      if (padConnected) { padConnected = false; pad.gas = pad.brake = pad.clutch = 0; padPrev = []; syncPedals(); note('Controller disconnected'); }
      return;
    }
    const fresh = !padConnected;
    if (fresh) { padConnected = true; note('Controller connected'); }
    const b = i => gp.buttons && gp.buttons[i] ? (typeof gp.buttons[i] === 'object' ? gp.buttons[i].value : gp.buttons[i]) : 0;
    const ax = gp.axes || [];
    const rt = b(7), lt = b(6);
    const ly = ax.length > 1 ? ax[1] : 0;
    const clutch = Math.max(0, Math.min(1, (-ly - 0.15) / 0.85));
    pad.gas = rt > 0.03 ? rt : 0;
    pad.brake = lt > 0.03 ? lt : 0;
    pad.clutch = clutch > 0.02 ? clutch : 0;
    syncPedals();
    if (fresh) { padPrev = Array.from({ length: 17 }, (_, i) => b(i) > 0.5); return; }
    const pressed = i => b(i) > 0.5 && !padPrev[i];
    if (pressed(9)) M._fo_toggle_ignition();
    if (pressed(1)) toggleAutoGear();
    if (pressed(2)) toggleTraction();
    if (pressed(3)) toggleAutoDrive();
    if (pressed(5)) M._fo_shift(1);
    if (pressed(4)) M._fo_shift(-1);
    if (pressed(14)) selectEngine(current - 1);
    if (pressed(15)) selectEngine(current + 1);
    if (pressed(12)) { const v = $('volume'); v.value = Math.min(1.5, parseFloat(v.value) + 0.1); M._fo_set_volume(parseFloat(v.value)); }
    if (pressed(13)) { const v = $('volume'); v.value = Math.max(0, parseFloat(v.value) - 0.1); M._fo_set_volume(parseFloat(v.value)); }
    padPrev = Array.from({ length: 17 }, (_, i) => b(i) > 0.5);
  }

  function bindHold(id, name) {
    const el = $(id);
    const down = e => {
      e.preventDefault();
      if (el.setPointerCapture) { try { el.setPointerCapture(e.pointerId); } catch (_) {} }
      held[name] = true;
      syncPedals();
    };
    const up = e => {
      if (e) e.preventDefault();
      held[name] = false;
      syncPedals();
    };
    el.addEventListener('pointerdown', down);
    el.addEventListener('pointerup', up);
    el.addEventListener('pointercancel', up);
    el.addEventListener('lostpointercapture', up);
    el.addEventListener('contextmenu', e => e.preventDefault());
  }

  function clearInputs() {
    held.gas = held.brake = held.clutch = false;
    keys.w = keys.s = keys.v = keys.b = false;
    syncPedals();
  }

  function selectEngine(i) {
    if (!M || count === 0) return;
    current = (i + count) % count;
    M._fo_select(current);
    select.value = String(current);
    redline = M._fo_engine_redline(current) || 8000;
    peakG = 0;
    $('blurb').textContent = M.UTF8ToString(M._fo_engine_blurb(current));
    $('gPeak').textContent = 'peak 0.00 g';
    if (gpsOn) M._fo_set_gps(1, gpsSpeed);
    clearInputs();
    setButton('autoDrive', false);
    setButton('ignition', false);
    autoDrive = false;
  }

  function setButton(id, on) {
    const b = $(id);
    if (b) b.classList.toggle('on', on);
  }

  function toggleAutoDrive() {
    if (!M) return;
    autoDrive = !autoDrive;
    M._fo_set_auto(autoDrive ? 1 : 0);
    setButton('autoDrive', autoDrive);
    note(autoDrive ? 'Auto-drive on' : 'Auto-drive off, you have the pedals');
  }

  function toggleAutoGear() {
    if (!M) return;
    autoGear = !autoGear;
    M._fo_set_auto_gear(autoGear ? 1 : 0);
    setButton('autoGear', autoGear);
    note(autoGear ? 'Automatic gearbox: just use the gas and brake' : 'Manual gearbox: shift up/down');
  }

  function toggleTraction() {
    if (!M) return;
    traction = !traction;
    M._fo_set_traction(traction ? 1 : 0);
    setButton('tractionBtn', traction);
    note(traction ? 'Traction control on' : 'Traction control off: expect wheelspin');
  }

  function enableAudio() {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) { note('Web Audio is not available; buttons still work'); return; }
      try { audioCtx = new AC({ sampleRate: 48000 }); }
      catch (_) { audioCtx = new AC(); }
      try {
        // One input channel keeps Firefox happy; a silent source feeds it.
        processor = audioCtx.createScriptProcessor(2048, 1, 2);
        if (audioCtx.createConstantSource) {
          const silent = audioCtx.createConstantSource();
          silent.offset.value = 0;
          silent.connect(processor);
          silent.start();
        }
      } catch (err) {
        processor = null;
        note('Audio could not start (' + err.message + '); buttons still work');
        return;
      }
      processor.onaudioprocess = e => {
        if (!audioOn || !M) return;
        lastAudioFill = performance.now();
        const left = e.outputBuffer.getChannelData(0), right = e.outputBuffer.getChannelData(1);
        const total = left.length;
        for (let off = 0; off < total; off += 512) {
          M._fo_fill();
          const p = M._fo_buffer() >> 2, h = M.HEAPF32;
          const n = Math.min(512, total - off);
          for (let i = 0; i < n; i++) {
            left[off + i] = h[p + 2 * i];
            right[off + i] = h[p + 2 * i + 1];
          }
        }
      };
      processor.connect(audioCtx.destination);
    }
    if (!processor) { note('Audio is not available; buttons still work'); return; }
    audioCtx.resume().then(() => {
      audioOn = true;
      lastAudioFill = performance.now();
      $('sound').textContent = 'Sound on';
      $('sound').classList.add('on');
      note(audioCtx.sampleRate === 48000 ? 'Sound on' : 'Sound on (browser runs at ' + audioCtx.sampleRate + ' Hz)');
    }).catch(() => note('Could not start audio; tap Enable sound again'));
  }

  function haversine(a, b) {
    const R = 6371000, rad = x => x * Math.PI / 180;
    const dLat = rad(b.latitude - a.latitude), dLon = rad(b.longitude - a.longitude);
    const s = Math.sin(dLat / 2) ** 2 + Math.cos(rad(a.latitude)) * Math.cos(rad(b.latitude)) * Math.sin(dLon / 2) ** 2;
    return 2 * R * Math.asin(Math.min(1, Math.sqrt(s)));
  }

  function stopGps() {
    gpsOn = false;
    if (gpsWatch != null && navigator.geolocation) navigator.geolocation.clearWatch(gpsWatch);
    gpsWatch = null; gpsLast = null; gpsSpeed = 0;
    if (M) M._fo_set_gps(0, 0);
    const b = $('gps'); b.classList.remove('on'); b.textContent = 'Use GPS speed';
  }

  function toggleGps() {
    if (!M) return;
    if (gpsOn) { stopGps(); note('GPS off'); return; }
    if (!navigator.geolocation) { note('GPS is not available in this browser'); return; }
    gpsOn = true;
    $('gps').classList.add('on');
    $('gps').textContent = 'GPS: waiting...';
    if (M._fo_get(12) === 0) M._fo_start_engine();
    note('GPS follows your real speed; keep this page open');
    gpsWatch = navigator.geolocation.watchPosition(pos => {
      if (!gpsOn) return;
      let speed = pos.coords.speed;
      if (speed == null || !isFinite(speed)) {
        if (gpsLast) {
          const dt = (pos.timestamp - gpsLast.timestamp) / 1000;
          if (dt > 0.2) speed = haversine(gpsLast.coords, pos.coords) / dt;
        }
      }
      if (speed == null || !isFinite(speed)) speed = 0;
      gpsLast = pos; gpsSpeed = Math.max(0, speed);
      M._fo_set_gps(1, gpsSpeed);
      $('gps').textContent = 'GPS ' + Math.round(gpsSpeed * 3.6) + ' km/h';
    }, err => {
      const why = err && err.message ? err.message : 'unavailable';
      stopGps();
      note('GPS: ' + why);
    }, { enableHighAccuracy: true, maximumAge: 1000, timeout: 15000 });
  }

  function update() {
    if (!M) return;
    const rpm = M._fo_get(0), thr = M._fo_get(1), brk = M._fo_get(2);
    const clutch = 1 - M._fo_get(3), g = M._fo_get(10), kmh = M._fo_get(6);
    const kw = M._fo_get(7), nm = M._fo_get(8), map = M._fo_get(4), gear = M._fo_get(11);
    const running = M._fo_get(12) !== 0, limiter = M._fo_get(13) !== 0;
    const slip = M._fo_get(9), launch = M._fo_get(17) !== 0, tcActive = M._fo_get(16) !== 0;
    const clutchSlip = M._fo_get(15) !== 0, automatic = M._fo_get(18) !== 0, tcOn = M._fo_get(19) !== 0;
    const auto = M._fo_get(20) !== 0, gps = M._fo_get(21) !== 0;

    $('rpm').textContent = Math.round(rpm);
    const rpmFill = $('rpmFill');
    rpmFill.style.width = Math.min(100, rpm / (redline * 1.08) * 100) + '%';
    rpmFill.style.background = limiter ? 'var(--red)' : (rpm > redline * 0.93 ? 'var(--orange)' : 'var(--green)');
    $('badge').textContent = limiter ? 'LIMIT' : (gear > 0 && rpm > redline * 0.93 ? 'SHIFT' : '');
    $('badge').classList.toggle('limit', limiter);

    $('gValue').textContent = (Math.abs(g) < 0.005 ? 0 : g).toFixed(2).replace(/^([^-])/, '+$1') + ' g';
    const gw = Math.min(1, Math.abs(g) / 1.6) * 50;
    $('gAccel').style.width = g >= 0 ? gw + '%' : '0%';
    $('gBrake').style.width = g < 0 ? gw + '%' : '0%';
    peakG = Math.max(peakG, Math.abs(g));
    $('gPeak').textContent = 'peak ' + peakG.toFixed(2) + ' g';

    $('gasFill').style.width = Math.min(100, thr * 100) + '%';
    $('brakeFill').style.width = Math.min(100, brk * 100) + '%';
    $('clutchFill').style.width = Math.min(100, clutch * 100) + '%';

    $('gear').textContent = gear === 0 ? 'N' : String(gear);
    $('kmh').textContent = Math.round(kmh);
    $('kw').textContent = Math.round(kw);
    $('nm').textContent = Math.round(nm);
    $('map').textContent = (map * 1.013).toFixed(2);

    $('running').textContent = running ? 'engine running' : 'engine off (press Ignition)';
    $('running').classList.toggle('on', running);
    $('gearbox').textContent = 'gearbox ' + (auto ? 'auto-drive' : automatic ? 'automatic' : 'manual');
    $('tc').textContent = 'traction ' + (tcOn ? 'on' : 'off');
    $('doing').textContent = launch ? 'launch control: let go of the brake'
      : Math.abs(slip) > 0.3 && kmh > 1 ? (slip > 0 ? 'wheelspin' : 'wheels locking')
      : tcActive ? 'traction control' : clutchSlip ? 'clutch slipping' : '';
    if (gps && !gpsOn) $('gps').textContent = 'GPS active';
  }

  let last = performance.now();
  function tick(now) {
    if (M) {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      // If the audio callback stalls (or sound is off), keep the simulation alive so controls respond.
      if (!audioOn || now - lastAudioFill > 150) M._fo_fill();
      pollGamepad();
      update();
    }
    requestAnimationFrame(tick);
  }

  async function start() {
    if (typeof createFiringOrder !== 'function') {
      note('The web build is missing firing-order.js; run web/build.sh');
      return;
    }
    M = await createFiringOrder();
    count = M._fo_engine_count();
    for (let i = 0; i < count; i++) {
      const opt = document.createElement('option');
      opt.value = String(i);
      opt.textContent = String(i + 1).padStart(2, '0') + '  ' + M.UTF8ToString(M._fo_engine_name(i));
      select.appendChild(opt);
    }
    selectEngine(0);
    setButton('tractionBtn', traction);
    M._fo_set_volume(parseFloat($('volume').value));

    select.addEventListener('change', () => selectEngine(parseInt(select.value, 10)));
    $('prev').addEventListener('click', () => selectEngine(current - 1));
    $('next').addEventListener('click', () => selectEngine(current + 1));
    $('ignition').addEventListener('click', () => { M._fo_toggle_ignition(); setButton('ignition', true); setTimeout(() => setButton('ignition', false), 180); });
    $('autoDrive').addEventListener('click', toggleAutoDrive);
    $('autoGear').addEventListener('click', toggleAutoGear);
    $('tractionBtn').addEventListener('click', toggleTraction);
    $('neutral').addEventListener('click', () => { M._fo_neutral(); note('Neutral'); });
    $('shiftUp').addEventListener('click', () => M._fo_shift(1));
    $('shiftDown').addEventListener('click', () => M._fo_shift(-1));
    $('volume').addEventListener('input', e => M._fo_set_volume(parseFloat(e.target.value)));
    $('sound').addEventListener('click', enableAudio);
    $('gps').addEventListener('click', toggleGps);

    bindHold('gas', 'gas');
    bindHold('brake', 'brake');
    bindHold('clutch', 'clutch');

    const keyMap = { KeyW: 'w', KeyS: 's', KeyV: 'v', KeyB: 'b' };
    window.addEventListener('keydown', e => {
      const k = keyMap[e.code];
      if (!k) return;
      e.preventDefault();
      if (!keys[k]) { keys[k] = true; syncPedals(); }
    });
    window.addEventListener('keyup', e => {
      const k = keyMap[e.code];
      if (!k) return;
      e.preventDefault();
      keys[k] = false;
      syncPedals();
    });
    window.addEventListener('blur', clearInputs);
    document.addEventListener('visibilitychange', () => { if (document.hidden) clearInputs(); });

    requestAnimationFrame(tick);
  }

  start().catch(err => {
    console.error(err);
    note('Could not load the simulation: ' + err);
  });
})();
