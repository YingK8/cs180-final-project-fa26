"""An original soundtrack for the demo video, made from scratch with numpy: 120 BPM, A minor (Am, F, C, G).

The song follows the video's timeline, which the video script passes in:
  0 s       pads alone; the arpeggio comes in with the simulation clips, a soft kick and hats build under them
  glitch    stutter blips while the simulation picture breaks up
  riser     a noise sweep and a snare roll while the phone's depth points sweep in
  drop      an impact and the full beat (kick, clap, hats, bass) on the first real photo
  end       a last impact, pads and arpeggio ring out, fade

Every object that appears gets a short pitched pop on the beat, and typing gets soft key clicks.
"""
import numpy as np
from scipy import signal

SR = 44100
BPM = 120
BEAT = 60 / BPM
BAR = 4 * BEAT
CHORDS = [(57, 60, 64), (53, 57, 60), (55, 60, 64), (55, 59, 62)]   # Am, F, C/G, G (MIDI notes), one bar each
BASS = [33, 29, 36, 31]                                                # A1, F1, C2, G1
PAD_GAIN, ARP_GAIN, POP_GAIN = 0.08, 0.4, 0.45                        # pads sit under the beat; arpeggio and pops on top


def hz(note):
    return 440.0 * 2 ** ((note - 69) / 12)


def chord_at(t):
    return int(t // BAR) % 4


def times(n):
    return np.arange(n) / SR


def add(buffer, sound, at, gain=1.0, pan=0.0):
    """Mix a mono or stereo sound into the stereo buffer at a time in seconds (pan -1 left .. 1 right)."""
    start = int(round(at * SR))
    if start >= len(buffer):
        return
    if sound.ndim == 1:
        sound = np.stack([sound * np.sqrt((1 - pan) / 2), sound * np.sqrt((1 + pan) / 2)], 1) * np.sqrt(2)
    end = min(len(buffer), start + len(sound))
    buffer[start:end] += gain * sound[:end - start]


def saw(freq, t, harmonics, rolloff=1.0):
    out = np.zeros_like(t)
    for k in range(1, harmonics + 1):
        if freq * k > 15000:
            break
        out += np.sin(2 * np.pi * freq * k * t + k) / k ** rolloff
    return out


def bandpass(x, low, high, order=2):
    return signal.sosfilt(signal.butter(order, [low, high], 'bandpass', fs=SR, output='sos'), x)


def highpass(x, cutoff, order=2):
    return signal.sosfilt(signal.butter(order, cutoff, 'highpass', fs=SR, output='sos'), x)


def lowpass(x, cutoff, order=2):
    return signal.sosfilt(signal.butter(order, cutoff, 'lowpass', fs=SR, output='sos'), x)


rng = np.random.default_rng(7)


def noise(seconds):
    return rng.standard_normal(int(seconds * SR))


# ---- one-shot sounds ----

def kick():
    t = times(int(0.5 * SR))
    phase = 2 * np.pi * np.cumsum(46 + 110 * np.exp(-t / 0.03)) / SR
    body = np.sin(phase) * np.exp(-t / 0.22)
    click = lowpass(noise(0.5), 4000) * np.exp(-t / 0.003) * 0.4
    return body + click


def clap():
    t = times(int(0.35 * SR))
    bursts = sum(np.exp(-np.clip(t - d, 0, None) / 0.008) * (t >= d) for d in (0.0, 0.011, 0.023))
    tail = np.exp(-t / 0.12)
    sound = bandpass(noise(0.35), 1200, 8000) * np.maximum(bursts * 0.7, tail * 0.5)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05) * 0.4
    return sound * 1.1 + tone


def hat(open_=False):
    length = 0.25 if open_ else 0.06
    t = times(int(length * SR))
    return highpass(noise(length), 7000, 4) * np.exp(-t / (0.12 if open_ else 0.03))


def pluck(freq, length=0.32, decay=0.11, bright=0.35):
    t = times(int(length * SR))
    tone = np.sin(2 * np.pi * freq * t) + bright * np.sin(4 * np.pi * freq * t) + bright * 0.4 * np.sin(6 * np.pi * freq * t)
    return tone * np.exp(-t / decay) * np.minimum(1, t / 0.002)


def pop(freq):
    t = times(int(0.25 * SR))
    tone = np.sin(2 * np.pi * freq * t + 3 * np.exp(-t / 0.01)) * np.exp(-t / 0.07)
    tick = highpass(noise(0.25), 3000) * np.exp(-t / 0.002) * 0.25
    return (tone + tick) * np.minimum(1, t / 0.001)


def key_click():
    t = times(int(0.03 * SR))
    return highpass(noise(0.03), 2500) * np.exp(-t / 0.004)


def impact():
    t = times(int(2.5 * SR))
    phase = 2 * np.pi * np.cumsum(32 + 60 * np.exp(-t / 0.08)) / SR
    boom = np.sin(phase) * np.exp(-t / 0.9)
    crash = lowpass(highpass(noise(2.5), 300), 9000) * np.exp(-t / 0.7) * 0.5
    return boom + crash


def blip(freq):
    t = times(int(0.05 * SR))
    square = np.sign(np.sin(2 * np.pi * freq * t))
    return np.round(square * np.exp(-t / 0.02) * 6) / 6          # coarse steps: a bit-crushed sound


def whoosh(length=0.35):
    t = times(int(length * SR))
    sweep = np.zeros_like(t)
    raw = noise(length)
    blocks = 16
    for b in range(blocks):
        part = slice(b * len(t) // blocks, (b + 1) * len(t) // blocks)
        centre = 400 * 2 ** (5 * b / blocks)
        sweep[part] = bandpass(raw, centre * 0.7, min(centre * 1.4, 18000))[part]
    return sweep * np.sin(np.pi * t / length) ** 2


def riser(length):
    t = times(int(length * SR))
    raw = noise(length)
    out = np.zeros_like(t)
    blocks = 64
    for b in range(blocks):
        part = slice(b * len(t) // blocks, (b + 1) * len(t) // blocks)
        out[part] = highpass(raw, 150 * 2 ** (6 * b / blocks))[part]
    tone_phase = 2 * np.pi * np.cumsum(140 * 2 ** (3.2 * t / length)) / SR
    tone = np.sin(tone_phase + 0.3 * np.sin(2 * np.pi * 6 * t))
    return (out * 0.6 + tone * 0.35) * (t / length) ** 2


# ---- parts ----

def pads(total, brightness):
    """Held chords, one per bar, with soft attack and release; brightness(t) = how many harmonics (a lowpass)."""
    left, right = np.zeros(total), np.zeros(total)
    for bar in range(int(np.ceil(total / SR / BAR))):
        start = bar * BAR
        length = BAR + 1.2
        t = times(int(length * SR))
        envelope = np.minimum(1, t / 0.35) * np.clip((length - t) / 1.2, 0, 1) ** 1.5
        harmonics = brightness(start)
        for note in CHORDS[bar % 4]:
            for buffer, cents in ((left, -7), (right, 7)):
                voice = saw(hz(note) * 2 ** (cents / 1200), t, harmonics, 1.4) + saw(hz(note - 12), t, max(2, harmonics // 2), 1.6) * 0.5
                begin = int(start * SR)
                end = min(total, begin + len(t))
                buffer[begin:end] += (voice * envelope)[:end - begin]
    return np.stack([left, right], 1)


def arpeggio(buffer, start, end, gain, decay=0.11, bright=0.35):
    pattern = [0, 1, 2, 3, 2, 1, 2, 3]
    step = BEAT / 4
    k = 0
    t = start
    while t < end - 1e-6:
        chord = CHORDS[chord_at(t)]
        tones = [chord[0] + 12, chord[1] + 12, chord[2] + 12, chord[0] + 24]
        note = tones[pattern[k % 8]]
        accent = 1.0 if k % 4 == 0 else 0.7
        sound = pluck(hz(note), decay=decay, bright=bright) * accent
        add(buffer, sound, t, gain, pan=-0.3)
        add(buffer, sound, t + 3 * step, gain * 0.35, pan=0.6)    # echo
        add(buffer, sound, t + 6 * step, gain * 0.15, pan=-0.6)
        k += 1
        t += step


def bassline(buffer, start, end, gain):
    step = BEAT / 2
    t = start
    k = 0
    while t < end - 1e-6:
        root = BASS[chord_at(t)] + (12 if k % 4 == 3 else 0)
        length = step * 0.9
        s = times(int(length * SR))
        envelope = np.minimum(1, s / 0.005) * (0.65 + 0.35 * np.exp(-s / 0.06)) * np.clip((length - s) / 0.02, 0, 1)
        note = saw(hz(root), s, 9, 1.1) * envelope
        add(buffer, lowpass(note, 900), t, gain)
        k += 1
        t += step


def sidechain(total, kicks, depth=0.55, recover=0.12):
    gain = np.ones(total)
    for at in kicks:
        start = int(at * SR)
        n = min(total - start, int(0.4 * SR))
        if n > 0:
            gain[start:start + n] = np.minimum(gain[start:start + n], 1 - depth * np.exp(-times(n) / recover))
    return gain


def reverb(stereo, seconds=2.2, decay=0.55):
    t = times(int(seconds * SR))
    out = np.zeros_like(stereo)
    for channel in range(2):
        response = rng.standard_normal(len(t)) * np.exp(-t / decay)
        response = lowpass(response, 6000)
        response /= np.sqrt((response ** 2).sum())
        out[:, channel] = signal.fftconvolve(stereo[:, channel], response)[:len(stereo)]
    return out


def make(duration, timeline):
    """The whole song as a (samples, 2) float array. timeline: drop, glitch, end (seconds), pops, keys, whooshes."""
    total = int(duration * SR)
    drop, glitch, end = timeline['drop'], timeline['glitch'], timeline['end']
    beats = np.arange(0, duration, BEAT)

    def brightness(at):
        if at < glitch:
            return int(3 + 7 * at / glitch)
        return 10 if at < end else 6
    pad = pads(total, brightness)
    fade = np.ones(total)                                     # the pads drop out for the riser, back at the drop
    g0, d0 = int(glitch * SR), int(drop * SR)
    fade[g0:d0] = np.linspace(1, 0.15, d0 - g0)
    pad *= fade[:, None]

    arp = np.zeros((total, 2))
    arpeggio(arp, timeline['arp_in'], glitch, 0.5, decay=0.09, bright=0.2)
    arpeggio(arp, drop, end, 0.6, bright=0.7)
    arpeggio(arp, end, end + 2 * BAR, 0.35, decay=0.2)

    drums = np.zeros((total, 2))
    kicks = []
    for at in beats:
        bar_beat = round(at / BEAT) % 4
        if timeline['arp_in'] + 2 * BAR <= at < glitch and bar_beat in (0, 2):   # a soft pulse under the simulation clips
            add(drums, kick(), at, 0.5)
        if drop <= at < end:
            add(drums, kick(), at, 1.0)
            kicks.append(at)
            if bar_beat in (1, 3):
                add(drums, clap(), at, 0.6, pan=0.05)
    for at in np.arange(timeline['arp_in'] + 4 * BAR, glitch, BEAT / 4):           # quiet 16th hats building
        add(drums, hat(), at, 0.08 + 0.16 * (at - timeline['arp_in']) / (glitch - timeline['arp_in']), pan=0.4)
    for at in np.arange(drop, end, BEAT / 2):
        offbeat = round(at / (BEAT / 2)) % 2 == 1
        add(drums, hat(open_=offbeat and round(at / BEAT) % 4 == 3), at, 0.4 if offbeat else 0.22, pan=0.35)
    for at in np.arange(timeline['busy'], end, BEAT / 4):                          # busier hats near the end
        add(drums, hat(), at, 0.18, pan=-0.35)

    bass = np.zeros((total, 2))
    bassline(bass, drop, end, 0.42)
    for bar in range(int(timeline['arp_in'] // BAR) + 2, int(glitch // BAR)):     # soft sub notes before the drop
        s = times(int(BAR * SR))
        add(bass, np.sin(2 * np.pi * hz(BASS[bar % 4] + 12) * s) * np.minimum(1, s / 0.2) * np.clip((BAR - s) / 0.3, 0, 1), bar * BAR, 0.25)

    effects = np.zeros((total, 2))
    for k, at in enumerate(np.arange(glitch - 0.5, glitch, BEAT / 8)):
        add(effects, blip(rng.uniform(250, 1800)), at, 0.18, pan=rng.uniform(-0.7, 0.7))
    add(effects, riser(drop - glitch - 0.06), glitch, 0.55)
    roll = list(np.arange(glitch, glitch + 1.0, BEAT / 2)) + list(np.arange(glitch + 1.0, glitch + 1.5, BEAT / 4)) + \
        list(np.arange(glitch + 1.5, drop - 0.07, BEAT / 8))
    for at in roll:
        add(effects, clap(), at, 0.1 + 0.3 * (at - glitch) / (drop - glitch), pan=0.1)
    for at in (drop, end):
        add(effects, impact(), at, 0.9)
    for at in timeline['whooshes']:
        add(effects, whoosh(), at - 0.3, 0.22)

    pops = np.zeros((total, 2))
    for k, at in enumerate(timeline['pops']):
        chord = CHORDS[chord_at(at)]
        note = chord[k % 3] + 24 + (12 if k % 6 >= 3 else 0)
        add(pops, pop(hz(note)), at, POP_GAIN, pan=0.5 * np.sin(k * 1.7))
    for at in timeline['keys']:
        add(pops, key_click(), at, 0.06 * rng.uniform(0.6, 1.0), pan=rng.uniform(-0.2, 0.2))

    duck = sidechain(total, kicks)[:, None]
    pad, arp = pad * PAD_GAIN, arp * ARP_GAIN
    dry = drums + effects + pops + (pad + arp + bass) * duck
    wet = reverb(pad + arp + pops + drums * 0.15 + effects * 0.3)
    mix = dry + 0.28 * wet

    master = np.ones(total)                                    # fade in a touch, fade out at the very end
    master[:int(0.05 * SR)] = np.linspace(0, 1, int(0.05 * SR))
    fade_from = int((duration - 2.5) * SR)
    master[fade_from:] = np.linspace(1, 0, total - fade_from) ** 2
    mix *= master[:, None]
    mix = np.tanh(1.3 * mix / np.abs(mix).max()) / np.tanh(1.3) * 0.92
    after_drop = slice(int(drop * SR), int(end * SR))
    return mix, {name: rms(part[after_drop]) for name, part in
                 (('pad', pad), ('arp', arp), ('drums', drums), ('bass', bass), ('pops', pops), ('effects', effects))}


def rms(x):
    return float(np.sqrt((x ** 2).mean()))


def write_wav(path, stereo):
    import wave
    data = (np.clip(stereo, -1, 1) * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(SR)
        out.writeframes(data.tobytes())
