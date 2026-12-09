# -*- coding: utf-8 -*-
"""
FM IQ Spectrum Analyser - core engine  (V1.0, 281126)
Author : Andrew Thornett - astronomy.me.uk - andrew@thornett.net
Licence: GNU AGPL-3.0-or-later

Reads FM IQ recordings (WAV / RF64 IQ from SDR#, HDSDR, SDRuno, SDR Console,
SDRangel .sdriq, SigMF, GQRX / rtl_sdr / HackRF / GNU Radio raw files),
works out the file settings automatically, demodulates FM (broadcast or
narrowband) and computes whole-file spectra, waterfalls, FM multiplex (MPX)
spectra and audio spectra.

This one module is shared by:
  * the GNU Radio version   (embedded as a GRC "Python Module" block)
  * the small-blocks GRC    (embedded as a GRC "Python Module" block)
  * the standalone program  (the same code with a Tk user interface added)
Only numpy is required for the engine; matplotlib for the plots.
"""

import os
import sys
import re
import json
import math
import struct
import time
import wave
import datetime

import numpy as np

APP_NAME = "FM IQ Spectrum Analyser"
APP_VERSION = "V1.0"
APP_DATE = "281126"
APP_AUTHOR = "Andrew Thornett"
APP_WEB = "astronomy.me.uk"
APP_EMAIL = "andrew@thornett.net"
TWO_PI = 2.0 * math.pi
AUDIO_RATE = 48000

# ----------------------------------------------------------------------------
# Sample formats
# ----------------------------------------------------------------------------
# key : (bytes per complex sample, description)
FORMATS = {
    "cf32":    (8,  "complex float32 (GNU Radio .cfile, GQRX .raw, SigMF cf32)"),
    "cf64":    (16, "complex float64"),
    "ci16":    (4,  "16-bit signed I/Q (WAV 16-bit, SDRangel 16-bit, .cs16)"),
    "ci24":    (6,  "24-bit packed signed I/Q (WAV 24-bit)"),
    "ci32":    (8,  "32-bit signed I/Q (WAV 32-bit integer)"),
    "ci32s24": (8,  "24-bit I/Q in 32-bit words (SDRangel 24-bit .sdriq)"),
    "cu8":     (2,  "8-bit unsigned I/Q (rtl_sdr .bin/.cu8, WAV 8-bit)"),
    "ci8":     (2,  "8-bit signed I/Q (HackRF .cs8)"),
}
FORMAT_KEYS = list(FORMATS.keys())


def bytes_per_sample(fmt):
    return FORMATS.get(fmt, FORMATS["cf32"])[0]


def convert_bytes(raw, fmt, swap_iq=False):
    """Convert raw little-endian bytes to complex64, scaled to +-1 full scale."""
    if fmt == "cf32":
        out = np.frombuffer(raw, dtype="<c8").astype(np.complex64, copy=True)
    elif fmt == "cf64":
        out = np.frombuffer(raw, dtype="<c16").astype(np.complex64)
    else:
        if fmt == "ci16":
            a = np.frombuffer(raw, dtype="<i2").astype(np.float32) * (1.0 / 32768.0)
        elif fmt == "cu8":
            a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 127.5) * (1.0 / 128.0)
        elif fmt == "ci8":
            a = np.frombuffer(raw, dtype=np.int8).astype(np.float32) * (1.0 / 128.0)
        elif fmt == "ci32":
            a = np.frombuffer(raw, dtype="<i4").astype(np.float32) * (1.0 / 2147483648.0)
        elif fmt == "ci32s24":
            a = np.frombuffer(raw, dtype="<i4").astype(np.float32) * (1.0 / 8388608.0)
        elif fmt == "ci24":
            b = np.frombuffer(raw, dtype=np.uint8)
            b = b[: (len(b) // 3) * 3].reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            v = np.where(v >= 0x800000, v - 0x1000000, v)
            a = v.astype(np.float32) * (1.0 / 8388608.0)
        else:
            raise ValueError("Unknown sample format: %s" % fmt)
        n = len(a) // 2
        out = np.empty(n, dtype=np.complex64)
        out.real = a[0:2 * n:2]
        out.imag = a[1:2 * n:2]
    if swap_iq:
        out = (out.imag + 1j * out.real).astype(np.complex64)
    return out


# ----------------------------------------------------------------------------
# File description
# ----------------------------------------------------------------------------
class IQInfo(object):
    """Everything needed to read an IQ file."""

    def __init__(self, path="", fmt="cf32", samp_rate=2.4e6, center_freq=100e6,
                 data_offset=0, data_bytes=0, swap_iq=False, source="defaults",
                 notes="", ok=False, tune_khz=0.0, stations=None):
        self.path = path
        self.tune_khz = float(tune_khz)
        self.stations = list(stations or [])
        self.fmt = fmt
        self.samp_rate = float(samp_rate)
        self.center_freq = float(center_freq)
        self.data_offset = int(data_offset)
        self.data_bytes = int(data_bytes)
        self.swap_iq = bool(swap_iq)
        self.source = source
        self.notes = notes
        self.ok = bool(ok)
        self.fix_length()

    # -- derived values --------------------------------------------------
    def fix_length(self):
        """Clip data_bytes to the file and to a whole number of samples."""
        bps = bytes_per_sample(self.fmt)
        if self.path and os.path.isfile(self.path):
            size = os.path.getsize(self.path)
            avail = max(0, size - self.data_offset)
            if self.data_bytes <= 0 or self.data_bytes > avail:
                self.data_bytes = avail
        self.data_bytes = (self.data_bytes // bps) * bps

    @property
    def bps(self):
        return bytes_per_sample(self.fmt)

    @property
    def n_samples(self):
        return self.data_bytes // self.bps

    @property
    def n_items(self):
        """Length in bytes as an int (for the GRC File Source 'length')."""
        return int(self.data_bytes)

    @property
    def duration(self):
        return self.n_samples / self.samp_rate if self.samp_rate > 0 else 0.0

    @property
    def name(self):
        return os.path.basename(self.path) if self.path else "(no file)"

    @property
    def label(self):
        if not self.ok:
            return "No IQ file loaded - press 'Open IQ file...'"
        return "%s  |  %s  |  %.3f Msps  |  centre %.4f MHz  |  %.1f s%s" % (
            self.name, self.fmt, self.samp_rate / 1e6, self.center_freq / 1e6,
            self.duration, "  |  I/Q swapped" if self.swap_iq else "")

    def to_dict(self):
        return dict(path=self.path, fmt=self.fmt, samp_rate=self.samp_rate,
                    center_freq=self.center_freq, data_offset=self.data_offset,
                    data_bytes=self.data_bytes, swap_iq=self.swap_iq,
                    source=self.source, notes=self.notes, ok=self.ok,
                    tune_khz=self.tune_khz, stations=self.stations)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)

    # -- for the GNU Radio File Source (small-blocks version) -------------
    @property
    def play_path(self):
        """The IQ file, or a short silent file if none is loaded."""
        if self.ok and os.path.isfile(self.path):
            return self.path
        import tempfile
        p = os.path.join(tempfile.gettempdir(), "fmiq_silence.cf32")
        if not os.path.isfile(p) or os.path.getsize(p) != 8 * 65536:
            np.zeros(65536, np.complex64).tofile(p)
        return p

    @property
    def play_offset(self):
        return self.data_offset if (self.ok and os.path.isfile(self.path)) else 0

    @property
    def play_length(self):
        return int(self.data_bytes) if (self.ok and os.path.isfile(self.path)) else 0

    @property
    def play_fmt(self):
        return self.fmt if (self.ok and os.path.isfile(self.path)) else "cf32"

    def __repr__(self):
        return "IQInfo(%s)" % self.label


# ----------------------------------------------------------------------------
# Detection of file settings
# ----------------------------------------------------------------------------
_EXT_FORMATS = {
    ".cfile": "cf32", ".cf32": "cf32", ".fc32": "cf32", ".complex": "cf32",
    ".raw": "cf32", ".c64": "cf32", ".dat": "cf32", ".iq": "cf32",
    ".cf64": "cf64", ".fc64": "cf64",
    ".cs16": "ci16", ".ci16": "ci16", ".sc16": "ci16", ".s16": "ci16", ".i16": "ci16",
    ".cu8": "cu8", ".bin": "cu8", ".u8": "cu8",
    ".cs8": "ci8", ".ci8": "ci8", ".s8": "ci8", ".sc8": "ci8",
}


def _num_unit(value, unit):
    v = float(value)
    u = (unit or "").lower()
    if u.startswith("g"):
        return v * 1e9
    if u.startswith("m"):
        return v * 1e6
    if u.startswith("k"):
        return v * 1e3
    return v


def parse_filename(name):
    """Return (samp_rate or None, center_freq or None) from a file name."""
    base = os.path.basename(name)
    fs = fc = None
    # GQRX: gqrx_20240101_120000_98500000_2400000_fc.raw
    m = re.search(r"gqrx_\d{8}_\d{6}_(\d+)_(\d+)_fc", base, re.I)
    if m:
        return float(m.group(2)), float(m.group(1))
    # SDR#: SDRSharp_20240101_120000Z_98500000Hz_IQ.wav
    m = re.search(r"_(\d{5,11})Hz_IQ", base, re.I)
    if m:
        fc = float(m.group(1))
    # HDSDR / SDRuno: ..._98500kHz_RF.wav, ..._98500kHz.wav
    if fc is None:
        m = re.search(r"_(\d+(?:\.\d+)?)kHz", base, re.I)
        if m:
            fc = float(m.group(1)) * 1e3
    # generic frequency: 98.5MHz, 98500000Hz, f98.5M
    if fc is None:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(GHz|MHz|kHz|Hz)(?![a-z])", base, re.I)
        if m:
            fc = _num_unit(m.group(1), m.group(2))
    # sample rate: 2.4Msps, 2400ksps, 2.4MSps, 250kS, fs2400000, sr2.4M
    m = re.search(r"(\d+(?:\.\d+)?)\s*([MkG]?)(?:sps|S/s|SPS|Sps|sa|S)(?![a-z])", base)
    if m and m.group(2):
        fs = _num_unit(m.group(1), m.group(2))
    if fs is None:
        m = re.search(r"(?:fs|sr|rate)[_=-]?(\d+(?:\.\d+)?)([MkG]?)", base, re.I)
        if m:
            fs = _num_unit(m.group(1), m.group(2))
    return fs, fc


def _parse_wav(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        hdr = f.read(12)
        if len(hdr) < 12 or hdr[0:4] not in (b"RIFF", b"RF64", b"BW64") or hdr[8:12] != b"WAVE":
            return None
        pos = 12
        fmt = None
        fs = None
        fc = None
        data_off = None
        data_len = None
        ds64_data = None
        notes = []
        while pos + 8 <= size:
            f.seek(pos)
            ch = f.read(8)
            if len(ch) < 8:
                break
            cid = ch[:4]
            clen = struct.unpack("<I", ch[4:8])[0]
            if cid == b"ds64":
                body = f.read(min(clen, 64))
                if len(body) >= 16:
                    _riff64, ds64_data = struct.unpack("<QQ", body[:16])
            elif cid == b"fmt ":
                body = f.read(min(clen, 64))
                tag, nch, rate, _brate, _align, bits = struct.unpack("<HHIIHH", body[:16])
                if tag == 0xFFFE and len(body) >= 26:
                    tag = struct.unpack("<H", body[24:26])[0]
                fs = float(rate)
                if nch != 2:
                    notes.append("WAV has %d channel(s); I/Q needs 2" % nch)
                if tag == 3 and bits == 32:
                    fmt = "cf32"
                elif tag == 3 and bits == 64:
                    fmt = "cf64"
                elif bits == 8:
                    fmt = "cu8"
                elif bits == 16:
                    fmt = "ci16"
                elif bits == 24:
                    fmt = "ci24"
                elif bits == 32:
                    fmt = "ci32"
            elif cid == b"auxi":
                body = f.read(min(clen, 256))
                if len(body) >= 36:
                    v = struct.unpack("<I", body[32:36])[0]
                    if v > 0:
                        fc = float(v)
            elif cid == b"data":
                data_off = pos + 8
                data_len = clen
                if clen == 0xFFFFFFFF and ds64_data:
                    data_len = ds64_data
                break
            pos += 8 + clen + (clen & 1)
    if data_off is None or fmt is None:
        return None
    return dict(fmt=fmt, samp_rate=fs, center_freq=fc, data_offset=data_off,
                data_bytes=data_len, notes="; ".join(notes))


def _parse_sdriq(path):
    with open(path, "rb") as f:
        h = f.read(32)
    if len(h) < 32:
        return None
    rate, fc, _ts, ssize, _filler, _crc = struct.unpack("<IQQIII", h)
    if not (1000 <= rate <= 200e6) or ssize not in (16, 24):
        return None
    return dict(fmt="ci16" if ssize == 16 else "ci32s24", samp_rate=float(rate),
                center_freq=float(fc), data_offset=32, data_bytes=0, notes="")


def _parse_sigmf(path):
    base = path
    for ext in (".sigmf-data", ".sigmf-meta", ".sigmf"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
    meta = base + ".sigmf-meta"
    data = base + ".sigmf-data"
    if not (os.path.isfile(meta) and os.path.isfile(data)):
        return None
    with open(meta, "r", encoding="utf-8") as f:
        m = json.load(f)
    g = m.get("global", {})
    dt = str(g.get("core:datatype", "cf32_le")).lower()
    notes = []
    if dt.endswith("_be"):
        notes.append("big-endian data not supported - result will be wrong")
    dt = dt.replace("_le", "").replace("_be", "")
    if dt.startswith("r"):
        notes.append("real (not complex) data - not an IQ file")
    fmt = dt if dt in FORMATS else "cf32"
    caps = m.get("captures", [{}]) or [{}]
    fc = caps[0].get("core:frequency")
    hb = caps[0].get("core:header_bytes", 0) or 0
    return dict(path=data, fmt=fmt, samp_rate=float(g.get("core:sample_rate", 0)) or None,
                center_freq=float(fc) if fc is not None else None,
                data_offset=int(hb), data_bytes=0, notes="; ".join(notes))


def detect(path):
    """Work out the settings of an IQ file. Always returns an IQInfo."""
    path = os.path.abspath(path)
    ext = os.path.splitext(path)[1].lower()
    lower = path.lower()
    found = None
    source = ""
    try:
        if lower.endswith((".sigmf-data", ".sigmf-meta", ".sigmf")):
            found = _parse_sigmf(path)
            source = "SigMF metadata"
        if found is None and ext == ".sdriq":
            found = _parse_sdriq(path)
            source = "SDRangel .sdriq header"
        if found is None:
            with open(path, "rb") as f:
                magic = f.read(4)
            if magic in (b"RIFF", b"RF64", b"BW64"):
                found = _parse_wav(path)
                source = "WAV header" + (" (RF64)" if magic != b"RIFF" else "")
    except Exception as e:  # damaged header - fall back to raw
        found = None
        source = "header unreadable (%s)" % e
    fs_name, fc_name = parse_filename(path)
    if found is None:
        fmt = _EXT_FORMATS.get(ext, "cf32")
        name_l = os.path.basename(lower)
        if "rtl" in name_l and ext in (".bin", ".raw", ".iq", ".dat"):
            fmt = "cu8"
        if "hackrf" in name_l and ext in (".bin", ".raw", ".iq", ".dat"):
            fmt = "ci8"
        found = dict(fmt=fmt, samp_rate=None, center_freq=None, data_offset=0,
                     data_bytes=0, notes="raw file - format guessed from extension '%s'" % ext)
        source = "file extension / name"
    notes = [found.get("notes", "")] if found.get("notes") else []
    fs = found.get("samp_rate") or fs_name
    fc = found.get("center_freq") or fc_name
    if found.get("samp_rate") is None and fs_name:
        source += " + sample rate from file name"
    if found.get("center_freq") is None and fc_name:
        source += " + centre frequency from file name"
    if not fs:
        fs = 2.048e6 if found["fmt"] == "cu8" else 2.4e6
        notes.append("sample rate unknown - PLEASE CHECK (guessed %.3f Msps)" % (fs / 1e6))
    if not fc:
        fc = 100e6
        notes.append("centre frequency unknown (set to 100 MHz)")
    info = IQInfo(path=found.get("path", path), fmt=found["fmt"], samp_rate=fs, center_freq=fc,
                  data_offset=found.get("data_offset", 0), data_bytes=found.get("data_bytes", 0),
                  source=source, notes="; ".join(n for n in notes if n), ok=True)
    return info


def read_samples(info, start, count):
    """Read `count` complex samples starting at sample `start`."""
    start = max(0, min(int(start), info.n_samples))
    count = max(0, min(int(count), info.n_samples - start))
    if count == 0:
        return np.zeros(0, dtype=np.complex64)
    with open(info.path, "rb") as f:
        f.seek(info.data_offset + start * info.bps)
        raw = f.read(count * info.bps)
    raw = raw[: (len(raw) // info.bps) * info.bps]
    return convert_bytes(raw, info.fmt, info.swap_iq)


def iter_samples(info, start=0, count=None, chunk=1 << 20):
    """Yield blocks of complex samples."""
    end = info.n_samples if count is None else min(info.n_samples, start + int(count))
    pos = int(start)
    with open(info.path, "rb") as f:
        while pos < end:
            n = min(chunk, end - pos)
            f.seek(info.data_offset + pos * info.bps)
            raw = f.read(n * info.bps)
            raw = raw[: (len(raw) // info.bps) * info.bps]
            if not raw:
                break
            x = convert_bytes(raw, info.fmt, info.swap_iq)
            pos += len(x)
            yield x


# ----------------------------------------------------------------------------
# DSP building blocks (numpy only)
# ----------------------------------------------------------------------------
def lowpass_taps(fs, cutoff, trans, max_taps=4001):
    """Windowed-sinc low-pass (Hamming), unity DC gain."""
    n = int(3.3 * fs / max(trans, 1.0))
    n = max(15, min(n, max_taps))
    if n % 2 == 0:
        n += 1
    m = np.arange(n) - (n - 1) / 2.0
    fc = cutoff / fs
    h = 2 * fc * np.sinc(2 * fc * m) * np.hamming(n)
    return (h / np.sum(h)).astype(np.float64)


def deemph_taps(fs, tau):
    """FIR approximation of the single-pole FM de-emphasis network."""
    if not tau or tau <= 0:
        return np.array([1.0])
    a = math.exp(-1.0 / (fs * tau))
    n = int(math.ceil(math.log(1e-4) / math.log(a)))
    h = (1 - a) * a ** np.arange(max(n, 1))
    return h / np.sum(h)


class FirDecim(object):
    """Streaming FIR filter + decimation using FFT overlap-save."""

    def __init__(self, taps, decim=1):
        self.h = np.asarray(taps, dtype=np.float64)
        self.N = len(self.h)
        self.D = max(1, int(decim))
        nfft = 1 << int(math.ceil(math.log2(max(8 * self.N, 4096))))
        self.nfft = nfft
        self.L = nfft - self.N + 1
        self.H = np.fft.fft(self.h, nfft)
        self.Hr = np.fft.rfft(self.h, nfft)
        self.hist = None
        self.phase = 0

    def process(self, x):
        if len(x) == 0:
            return x[:0]
        real = not np.iscomplexobj(x)
        if self.hist is None:
            self.hist = np.zeros(self.N - 1, dtype=x.dtype)
        buf = np.concatenate([self.hist, x])
        nx = len(x)
        y = np.empty(nx, dtype=np.float64 if real else np.complex128)
        for s in range(0, nx, self.L):
            seg = buf[s:s + self.nfft]
            if len(seg) < self.nfft:
                seg = np.concatenate([seg, np.zeros(self.nfft - len(seg), dtype=buf.dtype)])
            if real:
                Y = np.fft.irfft(np.fft.rfft(seg) * self.Hr, self.nfft)
            else:
                Y = np.fft.ifft(np.fft.fft(seg) * self.H)
            k = min(self.L, nx - s)
            y[s:s + k] = Y[self.N - 1:self.N - 1 + k]
        if self.N > 1:
            self.hist = buf[-(self.N - 1):]
        out = y[self.phase::self.D]
        self.phase = (self.phase - nx) % self.D
        return out.astype(np.float32 if real else np.complex64)


class LinResampler(object):
    """Streaming fractional resampler (linear interpolation) for band-limited signals."""

    def __init__(self, fin, fout):
        self.step = float(fin) / float(fout)
        self.t = 0.0
        self.last = None

    def process(self, x):
        if len(x) == 0:
            return x
        if self.last is None:
            buf = np.asarray(x, dtype=np.float64)
        else:
            buf = np.concatenate([[self.last], x]).astype(np.float64)
        lim = len(buf) - 1
        if self.t >= lim:
            cnt = 0
        else:
            cnt = int(math.ceil((lim - self.t) / self.step))
        pos = self.t + self.step * np.arange(cnt)
        pos = pos[pos < lim]
        i = pos.astype(np.int64)
        fr = pos - i
        out = buf[i] * (1 - fr) + buf[i + 1] * fr
        self.t = self.t + self.step * len(pos) - lim
        self.last = buf[-1]
        return out.astype(np.float32)


def plan(samp_rate):
    """Decimation plan shared by every version (GRC variables use this)."""
    fs = float(samp_rate)
    dec1 = max(1, int(fs // 200e3))
    quad = fs / dec1
    dec2 = max(1, int(quad // AUDIO_RATE))
    amid = quad / dec2
    return dict(dec1=dec1, quad_rate=quad, dec2=dec2, audio_mid=amid,
                resamp=AUDIO_RATE / amid)


def mode_params(quad_rate, mode):
    """mode 0 = broadcast WFM (75 kHz deviation), 1 = narrowband FM (5 kHz)."""
    if int(mode) == 1:
        dev, cut, acut, atr = 5e3, 8e3, 3.5e3, 1.0e3
    else:
        dev, cut, acut, atr = 75e3, 100e3, 15e3, 3.0e3
    cut = min(cut, 0.45 * quad_rate)
    trans = max(min(quad_rate - 2 * cut, cut), 1e3)
    return dict(dev=dev, chan_cut=cut, chan_trans=trans, audio_cut=acut, audio_trans=atr)


def chan_cut(quad_rate, mode):
    return mode_params(quad_rate, mode)["chan_cut"]


def chan_trans(quad_rate, mode):
    return mode_params(quad_rate, mode)["chan_trans"]


class FMChain(object):
    """Tune -> channel filter -> FM demod -> (MPX) -> de-emphasis/audio LPF -> 48 kHz audio."""

    def __init__(self, samp_rate, tune_hz=0.0, mode=0, tau=50e-6):
        self.fs = float(samp_rate)
        p = plan(self.fs)
        self.p = p
        mp = mode_params(p["quad_rate"], mode)
        self.mp = mp
        self.quad_rate = p["quad_rate"]
        self.tune = float(tune_hz)
        self.ph = 0.0
        self.chan = FirDecim(lowpass_taps(self.fs, mp["chan_cut"], mp["chan_trans"]), p["dec1"])
        self.gain = self.quad_rate / (TWO_PI * mp["dev"])
        self.prev = np.complex64(0)
        ah = lowpass_taps(self.quad_rate, mp["audio_cut"], mp["audio_trans"])
        ah = np.convolve(ah, deemph_taps(self.quad_rate, tau))
        self.aud = FirDecim(ah / np.sum(ah), p["dec2"])
        self.rs = LinResampler(p["audio_mid"], AUDIO_RATE)

    def process(self, x):
        n = len(x)
        if self.tune != 0.0:
            w = -TWO_PI * self.tune / self.fs
            ph = self.ph + w * np.arange(n)
            x = x * np.exp(1j * ph).astype(np.complex64)
            self.ph = float((self.ph + w * n) % TWO_PI)
        c = self.chan.process(x)
        if len(c) == 0:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        prev = np.concatenate([[self.prev], c[:-1]])
        mpx = (np.angle(c * np.conj(prev)) * self.gain).astype(np.float32)
        self.prev = c[-1]
        a = self.aud.process(mpx)
        audio = self.rs.process(a)
        return mpx, audio


# ----------------------------------------------------------------------------
# Whole-file analysis
# ----------------------------------------------------------------------------
def bh_window(n):
    a0, a1, a2, a3 = 0.35875, 0.48829, 0.14128, 0.01168
    k = np.arange(n) / (n - 1)
    return a0 - a1 * np.cos(TWO_PI * k) + a2 * np.cos(2 * TWO_PI * k) - a3 * np.cos(3 * TWO_PI * k)


def welch_real(x, fs, nfft=8192):
    """Averaged one-sided spectrum of a real signal in dB (full-scale sine = 0 dB)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < nfft:
        nfft = max(256, 1 << int(math.floor(math.log2(max(len(x), 256)))))
        if len(x) < nfft:
            x = np.concatenate([x, np.zeros(nfft - len(x))])
    w = bh_window(nfft)
    hop = nfft // 2
    nseg = max(1, (len(x) - nfft) // hop + 1)
    acc = np.zeros(nfft // 2 + 1)
    for i in range(nseg):
        seg = x[i * hop:i * hop + nfft]
        acc += np.abs(np.fft.rfft(seg * w)) ** 2
    acc /= nseg
    p = acc * 4.0 / (np.sum(w) ** 2)
    return np.fft.rfftfreq(nfft, 1.0 / fs), 10 * np.log10(p + 1e-20)


def _band_db(f, db, lo, hi, how="max"):
    m = (f >= lo) & (f <= hi)
    if not np.any(m):
        return -200.0
    v = db[m]
    return float(np.max(v) if how == "max" else np.median(v))


def find_stations(foff, spec_db, samp_rate, mode=0, max_n=12):
    """Find FM signals: smooth the power over one channel width and pick peaks.
    Returns [(offset_hz, level_db_above_floor), ...] strongest first."""
    nfft = len(spec_db)
    binw = samp_rate / nfft
    chw = 5e3 if int(mode) == 1 else 150e3
    k = int(max(3, min(nfft // 4, chw / binw)))
    p = 10 ** (spec_db / 10.0)
    # remove a DC spike before smoothing
    c = nfft // 2
    g = max(1, nfft // 2048)
    p[c - g:c + g + 1] = np.median(p[max(0, c - 8 * g):c + 8 * g + 1])
    sm = 10 * np.log10(np.convolve(p, np.ones(k) / k, mode="same") + 1e-20)
    floor = float(np.percentile(sm, 20))
    edge = k // 2
    order = np.argsort(sm)[::-1]
    out = []
    used = np.zeros(nfft, bool)
    used[:edge] = used[nfft - edge:] = True
    for i in order:
        if sm[i] - floor < 6 or len(out) >= max_n:
            break
        if used[i]:
            continue
        h = max(1, k // 2)
        if sm[i] < np.max(sm[max(0, i - h):i + h + 1]):
            continue
        out.append((float(foff[i]), float(sm[i] - floor)))
        r = int(chw / binw)
        used[max(0, i - r):i + r + 1] = True
    return out


def quick_scan(info, nfft=4096, segs=200, mode=0):
    """Fast averaged spectrum -> list of signals (used at start-up to pre-tune)."""
    n = info.n_samples
    if n < nfft:
        return []
    w = bh_window(nfft)
    acc = np.zeros(nfft)
    st = np.linspace(0, n - nfft, int(min(segs, n // nfft))).astype(np.int64)
    with open(info.path, "rb") as f:
        for s0 in st:
            f.seek(info.data_offset + int(s0) * info.bps)
            x = convert_bytes(f.read(nfft * info.bps), info.fmt, info.swap_iq)
            if len(x) == nfft:
                acc += np.abs(np.fft.fft(x * w)) ** 2
    db = np.fft.fftshift(10 * np.log10(acc / max(len(st), 1) + 1e-20))
    foff = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / info.samp_rate))
    return find_stations(foff, db, info.samp_rate, mode)


def analyse(info, tune_hz=0.0, mode=0, tau=50e-6, nfft=4096, max_segs=1500,
            wf_rows=300, demod_start=0.0, demod_seconds=10.0, progress=None):
    """Full analysis of an IQ file. Returns a dict of results."""
    t0 = time.time()
    n = info.n_samples
    if n < 16:
        raise ValueError("The file contains no IQ samples (check format/offset).")
    nfft = int(nfft)
    if n < nfft:
        nfft = max(64, 1 << int(math.floor(math.log2(n))))
    segs = int(min(max_segs, max(1, n // nfft)))
    starts = np.linspace(0, n - nfft, segs).astype(np.int64)
    rows = int(min(wf_rows, segs))
    w = bh_window(nfft).astype(np.float32)
    norm = 1.0 / (np.sum(w) ** 2)
    acc = np.zeros(nfft)
    wf = np.zeros((rows, nfft))
    wf_cnt = np.zeros(rows)
    p_t = np.zeros(segs)
    peak_abs = 0.0
    clip = 0
    total = 0
    with open(info.path, "rb") as f:
        for i, s in enumerate(starts):
            f.seek(info.data_offset + int(s) * info.bps)
            x = convert_bytes(f.read(nfft * info.bps), info.fmt, info.swap_iq)
            if len(x) < nfft:
                x = np.concatenate([x, np.zeros(nfft - len(x), np.complex64)])
            ab = np.maximum(np.abs(x.real), np.abs(x.imag))
            peak_abs = max(peak_abs, float(np.max(ab)))
            clip += int(np.sum(ab >= 0.999))
            total += nfft
            p_t[i] = float(np.mean(np.abs(x) ** 2))
            P = np.abs(np.fft.fft(x * w)) ** 2 * norm
            acc += P
            r = i * rows // segs
            wf[r] += P
            wf_cnt[r] += 1
            if progress and i % 50 == 0:
                progress(0.6 * i / segs, "Spectrum %d/%d" % (i, segs))
    acc /= segs
    wf /= np.maximum(wf_cnt, 1)[:, None]
    spec_db = np.fft.fftshift(10 * np.log10(acc + 1e-20))
    wf_db = np.fft.fftshift(10 * np.log10(wf + 1e-20), axes=1)
    foff = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / info.samp_rate))
    freqs = info.center_freq + foff
    times = starts / info.samp_rate
    row_times = np.array([times[(np.arange(segs) * rows // segs) == r].mean() if np.any(
        (np.arange(segs) * rows // segs) == r) else 0 for r in range(rows)])

    stations = find_stations(foff, spec_db, info.samp_rate, mode)
    peak_off = stations[0][0] if stations else 0.0

    # ---- FM demodulation of a section ---------------------------------
    if progress:
        progress(0.62, "FM demodulating")
    chain = FMChain(info.samp_rate, tune_hz, mode, tau)
    s0 = int(max(0.0, demod_start) * info.samp_rate)
    if s0 >= n:
        s0 = 0
    cnt = n - s0 if (demod_seconds is None or demod_seconds <= 0) else int(demod_seconds * info.samp_rate)
    mpx_parts, aud_parts = [], []
    done = 0
    for x in iter_samples(info, s0, cnt, chunk=1 << 19):
        m, a = chain.process(x)
        mpx_parts.append(m)
        aud_parts.append(a)
        done += len(x)
        if progress:
            progress(0.62 + 0.33 * done / max(cnt, 1), "FM demodulating %.0f%%" % (100.0 * done / max(cnt, 1)))
    mpx = np.concatenate(mpx_parts) if mpx_parts else np.zeros(0, np.float32)
    audio = np.concatenate(aud_parts) if aud_parts else np.zeros(0, np.float32)
    qr = chain.quad_rate
    mpx_f, mpx_db = welch_real(mpx, qr, 8192 if qr > 100e3 else 4096)
    aud_f, aud_db = welch_real(audio, AUDIO_RATE, 8192)

    pilot = _band_db(mpx_f, mpx_db, 18.9e3, 19.1e3, "max")
    pilot_ref = _band_db(mpx_f, mpx_db, 17.0e3, 18.5e3, "median")
    stereo = _band_db(mpx_f, mpx_db, 24e3, 52e3, "median")
    rds = _band_db(mpx_f, mpx_db, 55.5e3, 58.5e3, "median")
    hi_ref = _band_db(mpx_f, mpx_db, 60e3, 64e3, "median") if qr / 2 > 64e3 else -200
    dev_pk = float(np.percentile(np.abs(mpx), 99.9)) * chain.mp["dev"] if len(mpx) else 0.0
    aud_pk_f = float(aud_f[1 + int(np.argmax(aud_db[1:]))]) if len(aud_db) > 1 else 0.0
    stats = dict(
        file=info.name, path=info.path, fmt=info.fmt, samp_rate=info.samp_rate,
        center_freq=info.center_freq, samples=n, duration=info.duration,
        detected_from=info.source, notes=info.notes, swap_iq=info.swap_iq,
        mean_power_dbfs=10 * math.log10(float(np.mean(p_t)) + 1e-20),
        peak_sample=peak_abs, clip_percent=100.0 * clip / max(total, 1),
        strongest_offset_hz=peak_off, strongest_freq_hz=info.center_freq + peak_off,
        tune_offset_hz=tune_hz, tuned_freq_hz=info.center_freq + tune_hz,
        mode="Narrowband FM (5 kHz)" if int(mode) == 1 else "Broadcast WFM (75 kHz)",
        deemphasis_us=tau * 1e6 if tau else 0,
        quad_rate=qr, demod_start_s=s0 / info.samp_rate, demod_seconds=len(mpx) / qr if qr else 0,
        pilot_snr_db=pilot - pilot_ref, stereo_db=stereo - hi_ref if hi_ref > -200 else float("nan"),
        rds_db=rds - hi_ref if hi_ref > -200 else float("nan"),
        peak_deviation_khz=dev_pk / 1e3, audio_peak_hz=aud_pk_f,
        audio_rms_dbfs=10 * math.log10(float(np.mean(audio.astype(np.float64) ** 2)) + 1e-20) if len(audio) else -200,
        segments=segs, nfft=nfft, analysis_seconds=0.0)
    stats["stereo_pilot"] = stats["pilot_snr_db"] > 10 and int(mode) == 0
    stats["rds_likely"] = (int(mode) == 0 and not math.isnan(stats["rds_db"]) and stats["rds_db"] > 3)
    stats["analysis_seconds"] = time.time() - t0
    if progress:
        progress(1.0, "Done")
    return dict(info=info, freqs=freqs, foff=foff, spec_db=spec_db, wf_db=wf_db,
                wf_times=row_times, seg_times=times,
                power_db=10 * np.log10(p_t + 1e-20), mpx_f=mpx_f, mpx_db=mpx_db,
                aud_f=aud_f, aud_db=aud_db, audio=audio, mpx_rate=qr, stats=stats,
                stations=stations)


def summary_text(res):
    s = res["stats"]
    L = []
    L.append("%s %s (%s) - analysis summary" % (APP_NAME, APP_VERSION, APP_DATE))
    L.append("Generated: %s" % datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S"))
    L.append("")
    L.append("File            : %s" % s["path"])
    L.append("Format          : %s  (%s)" % (s["fmt"], FORMATS.get(s["fmt"], ("", ""))[1]))
    L.append("Settings from   : %s" % s["detected_from"])
    if s["notes"]:
        L.append("Notes           : %s" % s["notes"])
    L.append("Sample rate     : %.6f Msps" % (s["samp_rate"] / 1e6))
    L.append("Centre frequency: %.6f MHz" % (s["center_freq"] / 1e6))
    L.append("I/Q swapped     : %s" % ("yes" if s["swap_iq"] else "no"))
    L.append("Samples         : %d  (%.2f s)" % (s["samples"], s["duration"]))
    L.append("")
    L.append("RF mean power   : %.1f dBFS" % s["mean_power_dbfs"])
    L.append("Peak sample     : %.3f of full scale   clipped samples: %.4f %%" % (s["peak_sample"], s["clip_percent"]))
    L.append("Strongest signal: %.4f MHz (offset %+.1f kHz)" % (s["strongest_freq_hz"] / 1e6, s["strongest_offset_hz"] / 1e3))
    L.append("Spectrum        : %d FFTs of %d points averaged across the whole file" % (s["segments"], s["nfft"]))
    st = res.get("stations") or []
    if st:
        L.append("Signals found   : " + ",  ".join("%.4f MHz (%+.0f kHz, %.0f dB)" % (
            (s["center_freq"] + o) / 1e6, o / 1e3, lv) for o, lv in st[:8]))
    L.append("")
    L.append("FM demodulation : %s, de-emphasis %s" % (s["mode"], ("%.0f us" % s["deemphasis_us"]) if s["deemphasis_us"] else "off"))
    L.append("Tuned to        : %.4f MHz (offset %+.1f kHz)" % (s["tuned_freq_hz"] / 1e6, s["tune_offset_hz"] / 1e3))
    L.append("Section analysed: %.1f s from %.1f s   (MPX rate %.1f ksps)" % (s["demod_seconds"], s["demod_start_s"], s["quad_rate"] / 1e3))
    L.append("Peak deviation  : %.1f kHz (99.9th percentile)" % s["peak_deviation_khz"])
    L.append("19 kHz pilot    : %+.1f dB above local noise -> %s" % (
        s["pilot_snr_db"], "STEREO pilot present" if s["stereo_pilot"] else "no stereo pilot detected"))
    if not math.isnan(s["rds_db"]):
        L.append("57 kHz RDS band : %+.1f dB above 60-64 kHz floor -> %s" % (s["rds_db"], "RDS likely" if s["rds_likely"] else "no clear RDS"))
    L.append("Audio           : RMS %.1f dBFS, strongest audio component %.0f Hz" % (s["audio_rms_dbfs"], s["audio_peak_hz"]))
    L.append("Analysis time   : %.1f s" % s["analysis_seconds"])
    L.append("")
    L.append("%s - %s - %s" % (APP_AUTHOR, APP_WEB, APP_EMAIL))
    return "\n".join(L)


# ----------------------------------------------------------------------------
# Plots (matplotlib). `fig` may be a Figure from any backend.
# ----------------------------------------------------------------------------
def draw_rf_spectrum(ax, res):
    s = res["stats"]
    ax.plot(res["freqs"] / 1e6, res["spec_db"], lw=0.8, color="#1f5fa8")
    ax.axvline(s["tuned_freq_hz"] / 1e6, color="#d62728", lw=1, ls="--", label="tuned %.4f MHz" % (s["tuned_freq_hz"] / 1e6))
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Power (dBFS / bin)")
    ax.set_title("Whole-file averaged RF spectrum (%d FFTs x %d)" % (s["segments"], s["nfft"]))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(res["freqs"][0] / 1e6, res["freqs"][-1] / 1e6)


def draw_waterfall(ax, res, fig=None):
    wf = res["wf_db"]
    lo, hi = np.percentile(wf, 5), np.percentile(wf, 99.7)
    t = res["wf_times"]
    t1 = t[-1] if len(t) and t[-1] > 0 else res["stats"]["duration"]
    im = ax.imshow(wf, aspect="auto", origin="lower", cmap="viridis", vmin=lo, vmax=hi,
                   extent=[res["freqs"][0] / 1e6, res["freqs"][-1] / 1e6, 0, max(t1, 1e-6)],
                   interpolation="nearest")
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Time in file (s)")
    ax.set_title("Waterfall (whole file)")
    if fig is not None:
        cb = fig.colorbar(im, ax=ax, pad=0.01)
        cb.set_label("dBFS")


def draw_power_time(ax, res):
    ax.plot(res["seg_times"], res["power_db"], lw=0.8, color="#2ca02c")
    ax.set_xlabel("Time in file (s)")
    ax.set_ylabel("RF power (dBFS)")
    ax.set_title("Total RF power against time")
    ax.grid(True, alpha=0.3)


def draw_mpx(ax, res):
    s = res["stats"]
    f = res["mpx_f"] / 1e3
    ax.plot(f, res["mpx_db"], lw=0.8, color="#9467bd")
    marks = [(19, "19k pilot"), (38, "38k stereo"), (57, "57k RDS")] if "WFM" in s["mode"] else []
    for fk, lab in marks:
        if fk < f[-1]:
            ax.axvline(fk, color="grey", lw=0.8, ls=":")
            ax.text(fk, ax.get_ylim()[1], " " + lab, fontsize=7, va="top", rotation=90, color="grey")
    if "WFM" in s["mode"]:
        ax.axvspan(0.03, 15, color="#ffbb78", alpha=0.25, lw=0)
        if f[-1] > 53:
            ax.axvspan(23, 53, color="#98df8a", alpha=0.2, lw=0)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("dB (full deviation sine = 0 dB)")
    ax.set_title("FM multiplex (MPX) spectrum after demodulation - pilot %+.1f dB" % s["pilot_snr_db"])
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, f[-1])


def draw_audio(ax, res):
    ax.plot(res["aud_f"] / 1e3, res["aud_db"], lw=0.8, color="#ff7f0e")
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("dBFS")
    ax.set_title("Demodulated audio spectrum (48 kHz)")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 24)


def make_report_figure(res, fig=None):
    """Create (or fill) a figure with the four main plots + summary."""
    if fig is None:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(14, 9))
    fig.clf()
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.18, left=0.05, right=0.97, top=0.9, bottom=0.07)
    draw_rf_spectrum(fig.add_subplot(gs[0, 0]), res)
    draw_waterfall(fig.add_subplot(gs[0, 1]), res, fig)
    draw_mpx(fig.add_subplot(gs[1, 0]), res)
    draw_audio(fig.add_subplot(gs[1, 1]), res)
    s = res["stats"]
    fig.suptitle("%s %s  -  %s\n%s  |  %.3f Msps  |  centre %.4f MHz  |  %.1f s  |  pilot %s  |  peak dev %.1f kHz" % (
        APP_NAME, APP_VERSION, s["file"], s["fmt"], s["samp_rate"] / 1e6, s["center_freq"] / 1e6,
        s["duration"], "STEREO" if s["stereo_pilot"] else "none", s["peak_deviation_khz"]), fontsize=10)
    return fig


# ----------------------------------------------------------------------------
# Writing results
# ----------------------------------------------------------------------------
def today_tag():
    return datetime.date.today().strftime("%d%m%y")


def write_wav(path, audio, rate=AUDIO_RATE, gain=1.0):
    a = np.clip(np.asarray(audio, dtype=np.float64) * gain, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes((a * 32767).astype("<i2").tobytes())


def export_audio_wav(info, out_path, tune_hz=0.0, mode=0, tau=50e-6, gain=1.0, progress=None):
    """Demodulate the WHOLE file and write 16-bit mono 48 kHz audio."""
    chain = FMChain(info.samp_rate, tune_hz, mode, tau)
    n = info.n_samples
    done = 0
    with wave.open(out_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(AUDIO_RATE)
        for x in iter_samples(info, 0, None, chunk=1 << 20):
            _m, a = chain.process(x)
            a = np.clip(a.astype(np.float64) * gain, -1, 1)
            w.writeframes((a * 32767).astype("<i2").tobytes())
            done += len(x)
            if progress:
                progress(done / max(n, 1), "Writing audio %.0f%%" % (100.0 * done / max(n, 1)))
    return out_path


def save_archive(res, folder, include_audio=True, fig=None):
    """Offline archive: figure PNG, spectra CSV, summary TXT, settings JSON, audio WAV."""
    s = res["stats"]
    stem = os.path.splitext(s["file"])[0] + "_analysis_" + today_tag()
    out = os.path.join(folder, stem)
    os.makedirs(out, exist_ok=True)
    if fig is None:
        import matplotlib
        from matplotlib.figure import Figure
        fig = Figure(figsize=(14, 9))
        make_report_figure(res, fig)
    fig.savefig(os.path.join(out, stem + "_report.png"), dpi=120)
    np.savetxt(os.path.join(out, stem + "_rf_spectrum.csv"),
               np.column_stack([res["freqs"], res["spec_db"]]), delimiter=",",
               header="frequency_hz,power_dbfs", comments="", fmt="%.3f")
    np.savetxt(os.path.join(out, stem + "_mpx_spectrum.csv"),
               np.column_stack([res["mpx_f"], res["mpx_db"]]), delimiter=",",
               header="frequency_hz,level_db", comments="", fmt="%.3f")
    np.savetxt(os.path.join(out, stem + "_audio_spectrum.csv"),
               np.column_stack([res["aud_f"], res["aud_db"]]), delimiter=",",
               header="frequency_hz,level_dbfs", comments="", fmt="%.3f")
    np.savetxt(os.path.join(out, stem + "_power_vs_time.csv"),
               np.column_stack([res["seg_times"], res["power_db"]]), delimiter=",",
               header="time_s,power_dbfs", comments="", fmt="%.6f")
    with open(os.path.join(out, stem + "_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_text(res))
    st = dict(s)
    with open(os.path.join(out, stem + "_settings.json"), "w", encoding="utf-8") as f:
        json.dump(dict(file_settings=res["info"].to_dict(), results=st), f, indent=2, default=str)
    if include_audio and len(res["audio"]):
        write_wav(os.path.join(out, stem + "_audio_section.wav"), res["audio"])
    return out


# ----------------------------------------------------------------------------
# Manuals (embedded copies, written out if the HTML file is not beside the program)
# ----------------------------------------------------------------------------
_MANUALS_B64 = {
    'grc': ('FM_IQ_Spectrum_Analyser_GRC_Manual_281126.html', (
        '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'
    )),
    'small': ('FM_IQ_Spectrum_Analyser_SmallBlocks_Manual_281126.html', (
        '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'
    )),
    'standalone': ('FM_IQ_Spectrum_Analyser_Standalone_Manual_281126.html', (
        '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'
        '26P/D6Lz/wdTpIs='
    )),
}


def manual_path(which):
    """Find the manual HTML file beside the program, or write the embedded copy."""
    import base64
    import zlib
    import tempfile
    fname, blob = _MANUALS_B64.get(which, ("", ""))
    dirs = []
    try:
        dirs.append(os.path.dirname(os.path.abspath(sys.argv[0])))
    except Exception:
        pass
    dirs.append(os.getcwd())
    try:
        dirs.append(os.path.dirname(os.path.abspath(__file__)))
    except Exception:
        pass
    for d in dirs:
        p = os.path.join(d, fname)
        if fname and os.path.isfile(p):
            return p
    if not blob:
        return ""
    p = os.path.join(tempfile.gettempdir(), fname or ("FM_IQ_manual_%s.html" % which))
    with open(p, "wb") as f:
        f.write(zlib.decompress(base64.b64decode(blob)))
    return p


def open_manual(which):
    import webbrowser
    p = manual_path(which)
    if p:
        webbrowser.open("file:///" + p.replace("\\", "/").lstrip("/"))
    return p


# ----------------------------------------------------------------------------
# GNU Radio helpers - these are called from the GRC variables / push buttons.
# They do nothing while the flowgraph is only being edited in GNU Radio
# Companion (so no dialogs pop up in the editor).
# ----------------------------------------------------------------------------
def in_grc_editor():
    return any(m == "gnuradio.grc" or m.startswith("gnuradio.grc.") for m in list(sys.modules))


_KEEP = []          # keep matplotlib windows alive
_LAST = {}          # last analysis result (for the archive button)


def _qt():
    try:
        from PyQt5 import QtWidgets, QtCore
        app = QtWidgets.QApplication.instance()
        if app is None:
            return None, None, None
        return QtWidgets, QtCore, app
    except Exception:
        return None, None, None


def _qt_settings_dialog(QtWidgets, info):
    """Editable file-settings dialog (pre-filled with what was detected)."""
    dlg = QtWidgets.QDialog()
    dlg.setWindowTitle("%s - file settings" % APP_NAME)
    lay = QtWidgets.QFormLayout(dlg)
    lay.addRow(QtWidgets.QLabel("<b>%s</b>" % info.name))
    lay.addRow(QtWidgets.QLabel("Detected from: %s" % info.source))
    if info.notes:
        lab = QtWidgets.QLabel("<font color='#b00000'>%s</font>" % info.notes)
        lab.setWordWrap(True)
        lay.addRow(lab)
    cb = QtWidgets.QComboBox()
    for k in FORMAT_KEYS:
        cb.addItem("%s - %s" % (k, FORMATS[k][1]), k)
    cb.setCurrentIndex(FORMAT_KEYS.index(info.fmt) if info.fmt in FORMAT_KEYS else 0)
    fs = QtWidgets.QLineEdit("%.6f" % (info.samp_rate / 1e6))
    fc = QtWidgets.QLineEdit("%.6f" % (info.center_freq / 1e6))
    off = QtWidgets.QLineEdit(str(info.data_offset))
    sw = QtWidgets.QCheckBox("Swap I and Q (spectrum mirrored)")
    sw.setChecked(info.swap_iq)
    lay.addRow("Sample format", cb)
    lay.addRow("Sample rate (Msps)", fs)
    lay.addRow("Centre frequency (MHz)", fc)
    lay.addRow("Data offset (bytes)", off)
    lay.addRow("", sw)
    bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    lay.addRow(bb)
    if not dlg.exec_():
        return None
    try:
        info.fmt = cb.currentData()
        info.samp_rate = float(fs.text()) * 1e6
        info.center_freq = float(fc.text()) * 1e6
        info.data_offset = int(float(off.text()))
    except ValueError:
        pass
    info.swap_iq = sw.isChecked()
    info.data_bytes = 0
    info.fix_length()
    return info


def _tk_choose():
    import tkinter
    from tkinter import filedialog, simpledialog
    root = tkinter.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(title="Choose an FM IQ file", filetypes=FILE_TYPES)
    if not path:
        root.destroy()
        return None
    info = detect(path)
    v = simpledialog.askstring("File settings", "Format, sample rate (Msps), centre (MHz)\n(detected from %s)\n%s" % (
        info.source, info.notes), initialvalue="%s, %.6f, %.6f" % (info.fmt, info.samp_rate / 1e6, info.center_freq / 1e6))
    if v:
        try:
            a = [t.strip() for t in v.split(",")]
            info.fmt = a[0] if a[0] in FORMATS else info.fmt
            info.samp_rate = float(a[1]) * 1e6
            info.center_freq = float(a[2]) * 1e6
            info.data_bytes = 0
            info.fix_length()
        except Exception:
            pass
    root.destroy()
    return info


FILE_TYPES = [("IQ recordings", "*.wav *.sdriq *.sigmf-data *.sigmf-meta *.cfile *.cf32 *.fc32 *.raw *.iq *.bin "
               "*.cu8 *.cs8 *.cs16 *.dat *.complex"), ("All files", "*.*")]
_QT_FILTER = ("IQ recordings (*.wav *.WAV *.sdriq *.sigmf-data *.sigmf-meta *.cfile *.cf32 *.fc32 *.raw *.iq "
              "*.bin *.cu8 *.cs8 *.cs16 *.dat *.complex);;All files (*)")
_START_DIR = [os.path.expanduser("~")]


def choose_file(ask_settings=True):
    """Show the open-file dialog + settings dialog. Returns IQInfo or None."""
    QtWidgets, QtCore, app = _qt()
    if QtWidgets is not None:
        path, _f = QtWidgets.QFileDialog.getOpenFileName(None, "%s - choose an FM IQ file" % APP_NAME,
                                                         _START_DIR[0], _QT_FILTER)
        if not path:
            return None
        _START_DIR[0] = os.path.dirname(path)
        info = detect(path)
        if ask_settings:
            info = _qt_settings_dialog(QtWidgets, info)
        return info
    try:
        return _tk_choose()
    except Exception:
        return None


def open_iq():
    """GRC variable `iq`. Runs once when the flowgraph starts."""
    if in_grc_editor():
        return IQInfo()
    env = os.environ.pop("FMIQ_CFG", "")
    if env:
        try:
            return IQInfo.from_dict(json.loads(env))
        except Exception:
            pass
    for a in sys.argv[1:]:
        if os.path.isfile(a):
            return prepare(detect(a))
    info = choose_file()
    if info is None:
        return IQInfo()
    prepare(info)
    print("[FM IQ] %s" % info.label)
    print("[FM IQ] settings from: %s %s" % (info.source, info.notes))
    return info


def prepare(info):
    """Scan the file once and pre-tune to the strongest signal."""
    try:
        info.stations = quick_scan(info)
        if info.stations:
            info.tune_khz = round(info.stations[0][0] / 1e3, 1)
            print("[FM IQ] signals found: " + ", ".join("%.4f MHz" % ((info.center_freq + o) / 1e6)
                                                         for o, _l in info.stations[:8]))
    except Exception as e:
        print("[FM IQ] scan failed: %s" % e)
    return info


_BTN = {}


def _released(key, value):
    """True only on the press->release edge of a GRC push button (pressed=1, released=0)."""
    prev = _BTN.get(key, 0)
    _BTN[key] = value
    return bool(prev) and not value


def _later(fn, *args):
    """Run after the button's own Qt event has finished (so dialogs behave)."""
    QtWidgets, QtCore, app = _qt()
    if app is not None:
        QtCore.QTimer.singleShot(0, lambda: fn(*args))
    else:
        fn(*args)
    return 1


def relaunch(pressed):
    """'Open another IQ file' button: choose a file, then restart the flowgraph with it."""
    if in_grc_editor() or not _released("open", pressed):
        return 0
    return _later(_do_relaunch)


def _do_relaunch():
    info = choose_file()
    if info is None:
        return 0
    import subprocess
    env = dict(os.environ)
    prepare(info)
    env["FMIQ_CFG"] = json.dumps(info.to_dict())
    args = [a for a in sys.argv if not os.path.isfile(a) or a == sys.argv[0]]
    subprocess.Popen([sys.executable] + args, env=env)
    QtWidgets, QtCore, app = _qt()
    if app is not None:
        QtCore.QTimer.singleShot(300, app.closeAllWindows)
    return 1


def _busy(on):
    QtWidgets, QtCore, app = _qt()
    if app is None:
        return
    if on:
        app.setOverrideCursor(QtCore.Qt.WaitCursor)
    else:
        app.restoreOverrideCursor()
    app.processEvents()


def _message(text, title=APP_NAME):
    print("[FM IQ] " + text.replace("\n", " "))
    QtWidgets, QtCore, app = _qt()
    if app is not None:
        QtWidgets.QMessageBox.information(None, title, text)


def report(pressed, info, tune_khz=0.0, mode=0, tau=50e-6, nfft=4096, seconds=10.0):
    """'Whole-file spectrum report' button: full analysis + matplotlib window."""
    if in_grc_editor() or not _released("report", pressed):
        return 0
    return _later(_do_report, info, tune_khz, mode, tau, nfft, seconds)


def _do_report(info, tune_khz, mode, tau, nfft, seconds):
    if info is None or not getattr(info, "ok", False):
        _message("No IQ file is loaded.")
        return 0
    try:
        _busy(True)
        res = analyse(info, tune_khz * 1e3, mode, tau, nfft=nfft, demod_seconds=seconds)
        _LAST["res"] = res
        import matplotlib
        if _qt()[2] is not None:
            for be in ("QtAgg", "Qt5Agg"):
                try:
                    matplotlib.use(be, force=True)
                    break
                except Exception:
                    pass
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(14, 9))
        try:
            fig.canvas.manager.set_window_title("%s - %s" % (APP_NAME, info.name))
        except Exception:
            pass
        make_report_figure(res, fig)
        _KEEP.append(fig)
        plt.show(block=False)
        print(summary_text(res))
    except Exception as e:
        _message("Analysis failed: %s" % e)
    finally:
        _busy(False)
    return 1


def export_wav_button(pressed, info, tune_khz=0.0, mode=0, tau=50e-6):
    """'Export audio WAV' button: demodulate the whole file to a WAV."""
    if in_grc_editor() or not _released("wav", pressed):
        return 0
    return _later(_do_wav, info, tune_khz, mode, tau)


def _do_wav(info, tune_khz, mode, tau):
    if info is None or not getattr(info, "ok", False):
        _message("No IQ file is loaded.")
        return 0
    default = os.path.splitext(info.path)[0] + "_FMaudio_%s.wav" % today_tag()
    QtWidgets, QtCore, app = _qt()
    out = default
    if QtWidgets is not None:
        out, _f = QtWidgets.QFileDialog.getSaveFileName(None, "Save demodulated audio", default, "WAV (*.wav)")
        if not out:
            return 0
    try:
        _busy(True)
        export_audio_wav(info, out, tune_khz * 1e3, mode, tau)
        _busy(False)
        _message("Audio written to:\n%s" % out)
    except Exception as e:
        _busy(False)
        _message("Export failed: %s" % e)
    return 1


def archive_button(pressed, info, tune_khz=0.0, mode=0, tau=50e-6):
    """'Save analysis archive' button: analysis + PNG/CSV/TXT/JSON/WAV into a folder."""
    if in_grc_editor() or not _released("archive", pressed):
        return 0
    return _later(_do_archive, info, tune_khz, mode, tau)


def _do_archive(info, tune_khz, mode, tau):
    if info is None or not getattr(info, "ok", False):
        _message("No IQ file is loaded.")
        return 0
    QtWidgets, QtCore, app = _qt()
    folder = os.path.dirname(info.path)
    if QtWidgets is not None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(None, "Folder for the analysis archive", folder)
        if not folder:
            return 0
    try:
        _busy(True)
        res = _LAST.get("res")
        if res is None or res["info"].path != info.path or abs(res["stats"]["tune_offset_hz"] - tune_khz * 1e3) > 1:
            res = analyse(info, tune_khz * 1e3, mode, tau)
            _LAST["res"] = res
        out = save_archive(res, folder)
        _busy(False)
        _message("Archive saved in:\n%s" % out)
    except Exception as e:
        _busy(False)
        _message("Archive failed: %s" % e)
    return 1


def manual_button(pressed, which="grc"):
    if in_grc_editor() or not _released("manual_" + which, pressed):
        return 0
    return _later(open_manual, which)


# =============================================================================
# STANDALONE USER INTERFACE (Tk + matplotlib) - no GNU Radio needed
# =============================================================================
import threading
import queue
import subprocess
import tempfile

STANDALONE_TITLE = "%s %s (Standalone) %s - %s" % (APP_NAME, APP_VERSION, APP_DATE, APP_AUTHOR)


class App(object):
    def __init__(self, root, first_file=None):
        import tkinter as tk
        from tkinter import ttk
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        self.tk, self.ttk = tk, ttk
        self.Figure, self.Canvas, self.Toolbar = Figure, FigureCanvasTkAgg, NavigationToolbar2Tk
        self.root = root
        self.info = None
        self.res = None
        self.busy = False
        self.q = queue.Queue()
        self.audio_tmp = os.path.join(tempfile.gettempdir(), "fmiq_play_%d.wav" % os.getpid())
        self.player = None
        root.title(STANDALONE_TITLE)
        root.geometry("1400x900")
        root.minsize(1000, 650)

        # ---- toolbar ----------------------------------------------------
        bar = ttk.Frame(root, padding=4)
        bar.pack(side="top", fill="x")
        for text, cmd in [("Open IQ file...", self.open_file), ("File settings...", self.edit_settings),
                          ("Analyse", self.run_analysis), ("Play audio", self.play_audio),
                          ("Stop audio", self.stop_audio), ("Export audio WAV...", self.export_wav),
                          ("Save results archive...", self.save_archive), ("Manual", self.manual),
                          ("About", self.about)]:
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=2)

        # ---- settings ---------------------------------------------------
        sf = ttk.LabelFrame(root, text="Processing settings", padding=4)
        sf.pack(side="top", fill="x", padx=4)
        self.v_tune = tk.StringVar(value="0.0")
        self.v_mode = tk.StringVar(value="Broadcast WFM (75 kHz)")
        self.v_deemph = tk.StringVar(value="50 us (UK/Europe)")
        self.v_nfft = tk.StringVar(value="4096")
        self.v_segs = tk.StringVar(value="1500")
        self.v_start = tk.StringVar(value="0")
        self.v_secs = tk.StringVar(value="10")
        self.v_station = tk.StringVar(value="")

        def lab(t, c):
            ttk.Label(sf, text=t).grid(row=0, column=c, sticky="e", padx=(8, 2))
        lab("Tune offset (kHz)", 0)
        ttk.Entry(sf, textvariable=self.v_tune, width=9).grid(row=0, column=1)
        lab("Signals found", 2)
        self.cb_station = ttk.Combobox(sf, textvariable=self.v_station, width=34, state="readonly")
        self.cb_station.grid(row=0, column=3)
        self.cb_station.bind("<<ComboboxSelected>>", self.pick_station)
        lab("FM mode", 4)
        ttk.Combobox(sf, textvariable=self.v_mode, width=22, state="readonly",
                     values=["Broadcast WFM (75 kHz)", "Narrowband FM (5 kHz)"]).grid(row=0, column=5)
        lab("De-emphasis", 6)
        ttk.Combobox(sf, textvariable=self.v_deemph, width=16, state="readonly",
                     values=["50 us (UK/Europe)", "75 us (USA)", "off"]).grid(row=0, column=7)
        lab("FFT size", 8)
        ttk.Combobox(sf, textvariable=self.v_nfft, width=7, state="readonly",
                     values=["1024", "2048", "4096", "8192", "16384", "32768", "65536"]).grid(row=0, column=9)
        lab("FFTs averaged", 10)
        ttk.Entry(sf, textvariable=self.v_segs, width=7).grid(row=0, column=11)
        lab("Demod from (s)", 12)
        ttk.Entry(sf, textvariable=self.v_start, width=6).grid(row=0, column=13)
        lab("for (s, 0 = all)", 14)
        ttk.Entry(sf, textvariable=self.v_secs, width=6).grid(row=0, column=15)

        self.v_info = tk.StringVar(value="No file loaded - click 'Open IQ file...'")
        ttk.Label(root, textvariable=self.v_info, padding=(8, 2), foreground="#1f3f7f").pack(side="top", fill="x")

        # ---- plots ------------------------------------------------------
        self.nb = ttk.Notebook(root)
        self.nb.pack(side="top", fill="both", expand=True, padx=4, pady=2)
        self.figs = {}
        for key, title in [("rf", "RF spectrum"), ("wf", "Waterfall"), ("pt", "Power vs time"),
                           ("mpx", "FM MPX spectrum"), ("aud", "Audio spectrum"), ("all", "Report (all plots)")]:
            fr = ttk.Frame(self.nb)
            self.nb.add(fr, text=title)
            fig = Figure(figsize=(10, 6), dpi=100)
            cv = FigureCanvasTkAgg(fig, master=fr)
            tb = NavigationToolbar2Tk(cv, fr)
            tb.update()
            cv.get_tk_widget().pack(fill="both", expand=True)
            self.figs[key] = (fig, cv, tb)
        fr = ttk.Frame(self.nb)
        self.nb.add(fr, text="Summary")
        self.txt = tk.Text(fr, wrap="none", font=("Consolas", 10))
        self.txt.pack(fill="both", expand=True)
        self.figs["rf"][1].mpl_connect("button_press_event", self.click_rf)

        # ---- status -----------------------------------------------------
        st = ttk.Frame(root)
        st.pack(side="bottom", fill="x")
        self.v_status = tk.StringVar(value="Ready")
        ttk.Label(st, textvariable=self.v_status, padding=(6, 2)).pack(side="left")
        self.pb = ttk.Progressbar(st, length=300, maximum=1.0)
        self.pb.pack(side="right", padx=6, pady=2)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        root.after(100, self.poll)
        if first_file and os.path.isfile(first_file):
            root.after(200, lambda: self.load(first_file))
        else:
            root.after(300, self.open_file)       # choose the file after the program has opened

    # ---------------------------------------------------------------------
    def settings(self):
        try:
            tune = float(self.v_tune.get()) * 1e3
        except ValueError:
            tune = 0.0
        mode = 1 if self.v_mode.get().startswith("Narrow") else 0
        d = self.v_deemph.get()
        tau = 50e-6 if d.startswith("50") else (75e-6 if d.startswith("75") else 0.0)

        def num(v, dflt):
            try:
                return float(v.get())
            except ValueError:
                return dflt
        return dict(tune_hz=tune, mode=mode, tau=tau, nfft=int(num(self.v_nfft, 4096)),
                    max_segs=int(num(self.v_segs, 1500)), demod_start=num(self.v_start, 0.0),
                    demod_seconds=num(self.v_secs, 10.0))

    def status(self, text, frac=None):
        self.v_status.set(text)
        if frac is not None:
            self.pb["value"] = frac

    def poll(self):
        try:
            while True:
                kind, a, b = self.q.get_nowait()
                if kind == "progress":
                    self.status(b, a)
                elif kind == "done":
                    a()
                elif kind == "error":
                    self.busy = False
                    self.status("Error: %s" % a, 0)
                    from tkinter import messagebox
                    messagebox.showerror(APP_NAME, str(a))
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def background(self, work, finish, label):
        if self.busy:
            return
        self.busy = True
        self.status(label, 0)

        def run():
            try:
                r = work(lambda f, t: self.q.put(("progress", f, t)))
                self.q.put(("done", lambda: self._finish(finish, r), None))
            except Exception as e:
                self.q.put(("error", e, None))
        threading.Thread(target=run, daemon=True).start()

    def _finish(self, finish, r):
        self.busy = False
        finish(r)

    # ---------------------------------------------------------------------
    def open_file(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(title="%s - choose an FM IQ file" % APP_NAME, filetypes=FILE_TYPES,
                                       initialdir=_START_DIR[0])
        if p:
            _START_DIR[0] = os.path.dirname(p)
            self.load(p)

    def load(self, path):
        try:
            self.info = detect(path)
        except Exception as e:
            from tkinter import messagebox
            messagebox.showerror(APP_NAME, "Cannot read %s\n%s" % (path, e))
            return
        if self.edit_settings():
            self.run_analysis(first=True)

    def edit_settings(self):
        """Editable file-settings dialog (pre-filled with what was detected)."""
        if self.info is None:
            return False
        tk, ttk = self.tk, self.ttk
        info = self.info
        d = tk.Toplevel(self.root)
        d.title("File settings - %s" % info.name)
        d.transient(self.root)
        d.grab_set()
        fr = ttk.Frame(d, padding=10)
        fr.pack(fill="both", expand=True)
        ttk.Label(fr, text=info.name, font=("TkDefaultFont", 10, "bold")).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(fr, text="Detected from: " + info.source, wraplength=520).grid(row=1, column=0, columnspan=2, sticky="w")
        if info.notes:
            ttk.Label(fr, text=info.notes, foreground="#b00000", wraplength=520).grid(row=2, column=0, columnspan=2, sticky="w")
        vf = tk.StringVar(value="%s - %s" % (info.fmt, FORMATS[info.fmt][1]))
        vr = tk.StringVar(value="%.6f" % (info.samp_rate / 1e6))
        vc = tk.StringVar(value="%.6f" % (info.center_freq / 1e6))
        vo = tk.StringVar(value=str(info.data_offset))
        vs = tk.IntVar(value=1 if info.swap_iq else 0)
        rows = [("Sample format", ttk.Combobox(fr, textvariable=vf, width=60, state="readonly",
                                               values=["%s - %s" % (k, FORMATS[k][1]) for k in FORMAT_KEYS])),
                ("Sample rate (Msps)", ttk.Entry(fr, textvariable=vr, width=20)),
                ("Centre frequency (MHz)", ttk.Entry(fr, textvariable=vc, width=20)),
                ("Data offset (bytes)", ttk.Entry(fr, textvariable=vo, width=20))]
        for i, (t, w) in enumerate(rows):
            ttk.Label(fr, text=t).grid(row=3 + i, column=0, sticky="e", padx=4, pady=3)
            w.grid(row=3 + i, column=1, sticky="w", pady=3)
        ttk.Checkbutton(fr, text="Swap I and Q (spectrum mirrored)", variable=vs).grid(row=7, column=1, sticky="w")
        ok = [False]

        def accept():
            try:
                info.fmt = vf.get().split(" - ")[0]
                info.samp_rate = float(vr.get()) * 1e6
                info.center_freq = float(vc.get()) * 1e6
                info.data_offset = int(float(vo.get()))
                info.swap_iq = bool(vs.get())
                info.data_bytes = 0
                info.fix_length()
            except ValueError as e:
                from tkinter import messagebox
                messagebox.showerror(APP_NAME, "Invalid value: %s" % e, parent=d)
                return
            ok[0] = True
            d.destroy()
        b = ttk.Frame(fr)
        b.grid(row=8, column=0, columnspan=2, pady=(10, 0))
        ttk.Button(b, text="OK", command=accept).pack(side="left", padx=4)
        ttk.Button(b, text="Cancel", command=d.destroy).pack(side="left", padx=4)
        d.bind("<Return>", lambda e: accept())
        self.root.wait_window(d)
        if ok[0]:
            self.v_info.set(info.label)
        return ok[0]

    def run_analysis(self, first=False):
        if self.info is None:
            return self.open_file()
        s = self.settings()
        info = self.info

        def work(prog):
            if first:
                prog(0.0, "Scanning for signals")
                st = quick_scan(info, mode=s["mode"])
                if st:
                    s["tune_hz"] = round(st[0][0] / 100.0) * 100.0
            return analyse(info, s["tune_hz"], s["mode"], s["tau"], s["nfft"], s["max_segs"],
                           demod_start=s["demod_start"], demod_seconds=s["demod_seconds"], progress=prog)
        self.background(work, self.show_results, "Analysing %s" % info.name)

    def show_results(self, res):
        self.res = res
        s = res["stats"]
        self.v_tune.set("%.1f" % (s["tune_offset_hz"] / 1e3))
        st = res.get("stations") or []
        self.cb_station["values"] = ["%.4f MHz  (%+.1f kHz, %.0f dB)" % ((s["center_freq"] + o) / 1e6, o / 1e3, l)
                                     for o, l in st]
        self.stations = st
        self.v_station.set("")
        for key, fn in [("rf", draw_rf_spectrum), ("pt", draw_power_time), ("mpx", draw_mpx), ("aud", draw_audio)]:
            fig, cv, tb = self.figs[key]
            fig.clf()
            ax = fig.add_subplot(111)
            fn(ax, res)
            if key == "rf":
                ax.set_title(ax.get_title() + "  -  click a signal to tune to it")
            fig.tight_layout()
            cv.draw_idle()
        fig, cv, tb = self.figs["wf"]
        fig.clf()
        draw_waterfall(fig.add_subplot(111), res, fig)
        fig.tight_layout()
        cv.draw_idle()
        fig, cv, tb = self.figs["all"]
        make_report_figure(res, fig)
        cv.draw_idle()
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", summary_text(res))
        self.v_info.set(self.info.label)
        self.status("Analysis complete (%.1f s)" % s["analysis_seconds"], 1.0)

    def pick_station(self, _e=None):
        i = self.cb_station.current()
        if i >= 0 and i < len(getattr(self, "stations", [])):
            self.v_tune.set("%.1f" % (self.stations[i][0] / 1e3))
            self.run_analysis()

    def click_rf(self, ev):
        tb = self.figs["rf"][2]
        if self.res is None or ev.inaxes is None or ev.xdata is None or getattr(tb, "mode", ""):
            return
        off = ev.xdata * 1e6 - self.info.center_freq
        self.v_tune.set("%.1f" % (off / 1e3))
        self.run_analysis()

    # ---------------------------------------------------------------------
    def play_audio(self):
        if self.res is None or not len(self.res["audio"]):
            return
        self.stop_audio()
        write_wav(self.audio_tmp, self.res["audio"])
        try:
            if sys.platform.startswith("win"):
                import winsound
                winsound.PlaySound(self.audio_tmp, winsound.SND_FILENAME | winsound.SND_ASYNC)
            elif sys.platform == "darwin":
                self.player = subprocess.Popen(["afplay", self.audio_tmp])
            else:
                self.player = subprocess.Popen(["aplay", "-q", self.audio_tmp])
            self.status("Playing %.1f s of demodulated audio" % (len(self.res["audio"]) / AUDIO_RATE))
        except Exception as e:
            self.status("Cannot play audio: %s" % e)

    def stop_audio(self):
        try:
            if sys.platform.startswith("win"):
                import winsound
                winsound.PlaySound(None, 0)
            if self.player is not None:
                self.player.terminate()
                self.player = None
        except Exception:
            pass

    def export_wav(self):
        if self.info is None:
            return
        from tkinter import filedialog
        s = self.settings()
        default = os.path.splitext(self.info.name)[0] + "_FMaudio_%s.wav" % today_tag()
        p = filedialog.asksaveasfilename(title="Save demodulated audio (whole file)", defaultextension=".wav",
                                         initialdir=os.path.dirname(self.info.path), initialfile=default,
                                         filetypes=[("WAV", "*.wav")])
        if not p:
            return
        info = self.info
        self.background(lambda prog: export_audio_wav(info, p, s["tune_hz"], s["mode"], s["tau"], progress=prog),
                        lambda r: self.status("Audio written: %s" % r, 1.0), "Exporting audio")

    def save_archive(self):
        if self.res is None:
            return
        from tkinter import filedialog, messagebox
        folder = filedialog.askdirectory(title="Folder for the results archive",
                                         initialdir=os.path.dirname(self.info.path))
        if not folder:
            return
        try:
            out = save_archive(self.res, folder, fig=self.figs["all"][0])
            self.status("Archive saved: %s" % out, 1.0)
            messagebox.showinfo(APP_NAME, "Results archive saved in:\n%s" % out)
        except Exception as e:
            messagebox.showerror(APP_NAME, "Could not save archive: %s" % e)

    def manual(self):
        open_manual("standalone")

    def about(self):
        from tkinter import messagebox
        messagebox.showinfo(APP_NAME, "%s %s (Standalone)\n%s\n\nBy %s\n%s\n%s\n\nLicence: GNU AGPL-3.0-or-later" % (
            APP_NAME, APP_VERSION, APP_DATE, APP_AUTHOR, APP_WEB, APP_EMAIL))

    def quit(self):
        self.stop_audio()
        try:
            os.remove(self.audio_tmp)
        except OSError:
            pass
        self.root.destroy()


def main():
    import tkinter as tk
    root = tk.Tk()
    first = sys.argv[1] if len(sys.argv) > 1 else None
    App(root, first)
    root.mainloop()


if __name__ == "__main__":
    main()
