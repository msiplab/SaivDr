"""Generate the logo of SaivDr

A cube, standing for volumetric data, each face of which shows a windowed
oblique cosine wave as a directional (non-separable) atom. Only a few tiles
are strong, which stands for the sparsity.

This script saves the following files to docs/images:

    saivdr_icon.png       640x640 icon (e.g., for File Exchange)
    saivdr_logo.png       horizontal logo for light backgrounds
    saivdr_logo_dark.png  horizontal logo for dark backgrounds

Usage:

    python3 docs/saivdr_logo.py

Requirements: Python 3.10, NumPy, Google Chrome or Chromium (headless, with
access to Google Fonts for the typeface Old Standard TT)

Copyright (c) 2026, Shogo MURAMATSU, All rights reserved.
"""
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np

COLOR = {'z': (0x2F, 0x79, 0xBD), 'x': (0x4B, 0x8A, 0x3A), 'y': (0xC8, 0x5A, 0x18)}
BACKGROUND = {False: '#FFFFFF', True: '#161A22'}
FOREGROUND = {False: '#111111', True: '#F4F4F2'}
FONT = "'Old Standard TT', 'Latin Modern Roman', Georgia, serif"
PAGE = ('<!doctype html><html><head><meta charset="utf-8">'
        '<link href="https://fonts.googleapis.com/css2?family=Old+Standard+TT&display=swap" rel="stylesheet">'
        '<style>body{{margin:0;background:transparent}}svg{{display:block}}</style></head>'
        '<body>{}</body></html>')


def hexcolor(c):
    return '#%02X%02X%02X' % tuple(c)


def view(direction):
    """Orthographic projection onto the screen seen from the direction"""
    v = np.array(direction, float)
    v /= np.linalg.norm(v)
    r = np.cross([0, 0, 1], v)
    r /= np.linalg.norm(r)
    u = np.cross(v, r)
    return v, (lambda p: np.array([p @ r, -(p @ u)]))


def polygon(points, fill, opacity, extra=''):
    pts = ' '.join(f'{a:.4f},{b:.4f}' for a, b in points)
    return f'<polygon points="{pts}" fill="{fill}" fill-opacity="{opacity:.2f}" {extra}/>'


NAME = 'SaivDr'
ICON = (160, 160, 78)   # position and scale of the graphic in the icon
LOGO = (110, 100, 50)   # position and scale of the graphic in the logo
NTILES = 6              # number of tiles per side of a face
GAP = 0.82              # size of a tile relative to its cell
GAMMA = 1.15
# angle (deg), frequency and phase of the wave on each face
WAVE = {'z': (45, 1.9, 0.0), 'x': (-30, 1.5, 0.9), 'y': (62, 2.3, 0.3)}


def atom(a, b, angle, frequency, phase):
    """Windowed oblique cosine on [-1,1]^2 as a directional atom"""
    t = np.deg2rad(angle)
    u = a * np.cos(t) + b * np.sin(t)
    return np.cos(np.pi * frequency * u + phase) * np.exp(-(a * a + b * b) / 2.6)


def graphic(dark=False):
    _, proj = view([1, 1, 1])
    grid = np.linspace(-1, 1, NTILES + 1)
    lowest = 0.22 if dark else 0.16
    shapes = []
    for axis in 'zxy':
        values = {(i, j): atom((grid[i] + grid[i + 1]) / 2, (grid[j] + grid[j + 1]) / 2, *WAVE[axis])
                  for i in range(NTILES) for j in range(NTILES)}
        vmax = max(abs(v) for v in values.values())
        for (i, j), value in values.items():
            a0, a1, b0, b1 = grid[i], grid[i + 1], grid[j], grid[j + 1]
            corners = {'z': [(a0, b0, 1), (a1, b0, 1), (a1, b1, 1), (a0, b1, 1)],
                       'x': [(1, a0, b0), (1, a1, b0), (1, a1, b1), (1, a0, b1)],
                       'y': [(a0, 1, b0), (a1, 1, b0), (a1, 1, b1), (a0, 1, b1)]}[axis]
            corners = np.array(corners, float)
            center = corners.mean(0)
            corners = center + GAP * (corners - center)
            weight = (max(value, 0) / vmax) ** GAMMA   # positive lobes are strong
            shapes.append(polygon([proj(p) for p in corners], hexcolor(COLOR[axis]),
                                  lowest + (1 - lowest) * weight))
    return '\n'.join(shapes)


def icon_svg(dark):
    return (f'<svg viewBox="0 0 320 320" width="320" height="320">'
            f'<rect width="320" height="320" rx="40" fill="{BACKGROUND[dark]}"/>'
            f'<g transform="translate({ICON[0]} {ICON[1]}) scale({ICON[2]})">{graphic(dark)}</g></svg>')


def logo_svg(dark):
    return (f'<svg viewBox="0 0 680 200" width="680" height="200">'
            f'<rect width="680" height="200" rx="24" fill="{BACKGROUND[dark]}"/>'
            f'<g transform="translate({LOGO[0]} {LOGO[1]}) scale({LOGO[2]})">{graphic(dark)}</g>'
            f'<text x="215" y="128" font-size="86" style="font-family: {FONT}" '
            f'fill="{FOREGROUND[dark]}">{NAME}</text></svg>')


def render(svg, width, height, pngfile):
    """Render the SVG to a PNG file of twice the size with headless Chrome"""
    chrome = next((c for c in ('google-chrome', 'chromium', 'chromium-browser') if shutil.which(c)), None)
    if chrome is None:
        raise RuntimeError('Google Chrome or Chromium is required')
    with tempfile.TemporaryDirectory() as tmpdir:
        page = pathlib.Path(tmpdir) / 'logo.html'
        page.write_text(PAGE.format(svg), encoding='utf-8')
        subprocess.run([chrome, '--headless=new', '--disable-gpu', '--hide-scrollbars',
                        '--default-background-color=00000000', '--force-device-scale-factor=2',
                        f'--window-size={width},{height}', '--virtual-time-budget=5000',
                        f'--screenshot={pngfile}', page.as_uri()],
                       check=True, capture_output=True)


if __name__ == '__main__':
    imgdir = pathlib.Path(__file__).resolve().parent / 'images'
    stem = NAME.lower()
    render(icon_svg(False), 320, 320, imgdir / f'{stem}_icon.png')
    render(logo_svg(False), 680, 200, imgdir / f'{stem}_logo.png')
    render(logo_svg(True), 680, 200, imgdir / f'{stem}_logo_dark.png')
