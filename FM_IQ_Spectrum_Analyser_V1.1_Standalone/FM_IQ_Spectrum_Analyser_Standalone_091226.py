# -*- coding: utf-8 -*-
"""
FM IQ Spectrum Analyser - core engine  (V1.1 BETA, 091226)
Author : Andrew Thornett - astronomy.me.uk - andrew@thornett.net
Licence: GNU AGPL-3.0-or-later
Problems and feedback: contact@astronomy.me.uk

BETA software - amateur-produced, kept permanently in beta. No guarantees of
any kind (that it works, that its results are right, or of security) and no
liability for any damage or loss. Use it at your own risk.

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
APP_VERSION = "V1.1"
APP_DATE = "091226"
APP_STATUS = "BETA"
APP_AUTHOR = "Andrew Thornett"
APP_WEB = "astronomy.me.uk"
APP_EMAIL = "andrew@thornett.net"
APP_CONTACT = "contact@astronomy.me.uk"
APP_DISCLAIMER = ("BETA software. This is amateur-produced software and is kept permanently in beta. "
                  "It comes with no guarantees of any kind: no guarantee that it works correctly or that "
                  "its results are right, and no guarantee of security. The author accepts no liability "
                  "for any damage or loss, however caused, from using it. Use it at your own risk. "
                  "Please report any problems to " + APP_CONTACT + ".")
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
    L.append("%s %s %s (%s) - analysis summary" % (APP_NAME, APP_VERSION, APP_STATUS, APP_DATE))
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
    L.append("")
    import textwrap
    L.extend(textwrap.wrap(APP_DISCLAIMER, 78))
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
    'grc': ('FM_IQ_Spectrum_Analyser_GRC_Manual_091226.html', (
        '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'
    )),
    'small': ('FM_IQ_Spectrum_Analyser_SmallBlocks_Manual_091226.html', (
        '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'
        'w24='
    )),
    'standalone': ('FM_IQ_Spectrum_Analyser_Standalone_Manual_091226.html', (
        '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'
        'PTwIRg=='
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
    dlg.setWindowTitle("%s %s %s - file settings" % (APP_NAME, APP_VERSION, APP_STATUS))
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
    disc = QtWidgets.QLabel("<small>%s</small>" % APP_DISCLAIMER)
    disc.setWordWrap(True)
    disc.setMinimumWidth(460)
    lay.addRow(disc)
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

STANDALONE_TITLE = "%s %s %s (Standalone) %s - %s" % (APP_NAME, APP_VERSION, APP_STATUS, APP_DATE, APP_AUTHOR)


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

        # ---- BETA disclaimer (always visible at the bottom of the window) --
        ttk.Label(root, text=APP_DISCLAIMER, wraplength=1360, justify="left", foreground="#7a4a00",
                  padding=(6, 2)).pack(side="bottom", fill="x")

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
        messagebox.showinfo(APP_NAME, "%s %s %s (Standalone)\n%s\n\nBy %s\n%s\n%s\n\n"
                            "Licence: GNU AGPL-3.0-or-later\n\n%s" % (
            APP_NAME, APP_VERSION, APP_STATUS, APP_DATE, APP_AUTHOR, APP_WEB, APP_EMAIL, APP_DISCLAIMER))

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
