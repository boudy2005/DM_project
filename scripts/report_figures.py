"""Charts for the report, drawn as SVG so they share the page's fonts. Units are millimetres.

One colour rule everywhere: red means failing or high risk, grey means everything else.
"""
import math

import pandas as pd

from publication import ROOT, df

INK, MUTED, BAR, HAIR, RED = '#48346b', '#675a77', '#48346b', '#e3dae9', '#d2453b'
HIGH, MEDIUM, LOW, PANEL = RED, '#d98b1f', '#0f9d8a', '#f6f1fb'
PT = 0.3528  # one point in millimetres


def svg(width, height, parts):
    return (f'<svg width="{width}mm" height="{height}mm" viewBox="0 0 {width} {height}" '
            f'xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>')


def text(x, y, value, size=8, colour=MUTED, anchor='start', strong=False):
    weight = 700 if strong else 400
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-weight="{weight}" font-size="{size * PT:.2f}" fill="{colour}" '
            f'text-anchor="{anchor}">{value}</text>')


def rect(x, y, width, height, colour):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="{colour}"/>'


def line(x1, y1, x2, y2, colour=HAIR, weight=0.2, dash=''):
    extra = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{colour}" stroke-width="{weight}"{extra}/>'


def dot(x, y, radius, colour):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{colour}"/>'


def box(x, y, width, height, title, *lines, filled=False):
    """A rounded node for the overview diagram."""
    fill, ink, note = (INK, '#ffffff', '#c6d0e0') if filled else ('#ffffff', INK, MUTED)
    middle = y + height / 2 - (len(lines) * 3.7) / 2 + 1.1
    parts = [f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" rx="1.6" fill="{fill}" '
             f'stroke="{INK}" stroke-width="0.35"/>', text(x + width / 2, middle, title, 9.5, ink, 'middle', True)]
    parts += [text(x + width / 2, middle + 4 + i * 3.7, value, 8, note, 'middle') for i, value in enumerate(lines)]
    return ''.join(parts)


def arrow(x1, y1, x2, y2):
    angle = math.atan2(y2 - y1, x2 - x1)
    wing = lambda turn: f'{x2 - 1.9 * math.cos(angle + turn):.2f},{y2 - 1.9 * math.sin(angle + turn):.2f}'
    return line(x1, y1, x2, y2, INK, 0.3) + f'<polygon points="{x2:.2f},{y2:.2f} {wing(0.45)} {wing(-0.45)}" fill="{INK}"/>'


def pipeline():
    """The path from the two course files to the saved models."""
    wide, gap, high, pair = 30, 6.5, 14.5, 4.5
    x = [i * (wide + gap) for i in range(5)]
    top, bottom, centre = 7, 7 + high + pair, 7 + high + pair / 2
    parts = [f'<rect x="{x[i] - 2:.2f}" y="0" width="{wide + 4:.2f}" height="{bottom + high + 3}" rx="2" fill="{PANEL}"/>'
             for i in (0, 2, 4)]
    parts += [text(x[i] + wide / 2, 4, name, 8, MUTED, 'middle', True)
              for i, name in enumerate(['Source files', 'One table', 'Split by student', 'Train and test', 'Saved models'])]
    parts += [box(x[0], top, wide, high, 'Mathematics', '395 records'),
              box(x[0], bottom, wide, high, 'Portuguese', '649 records'),
              box(x[1], centre - 11, wide, 22, '1,044 records', '30 attributes', 'and 3 grades'),
              box(x[2], centre - 11, wide, 22, 'Grouped split', '662 profiles, never', 'on both sides', filled=True),
              box(x[3], top, wide, high, '835 training', '5-fold grouped', 'cross-validation'),
              box(x[3], bottom, wide, high, '209 test', 'never used', 'for training'),
              box(x[4], top, wide, high, 'Without grades', 'gradient boosting', '+ random forest'),
              box(x[4], bottom, wide, high, 'With G1 and G2', 'random forest')]
    mid_top, mid_bottom = top + high / 2, bottom + high / 2
    parts += [arrow(x[0] + wide, mid_top, x[1] - 0.3, centre - 4), arrow(x[0] + wide, mid_bottom, x[1] - 0.3, centre + 4),
              arrow(x[1] + wide, centre, x[2] - 0.3, centre),
              arrow(x[2] + wide, centre - 4, x[3] - 0.3, mid_top), arrow(x[2] + wide, centre + 4, x[3] - 0.3, mid_bottom),
              arrow(x[3] + wide, mid_top, x[4] - 0.3, mid_top), arrow(x[3] + wide, mid_bottom, x[4] - 0.3, mid_bottom)]
    return f'<svg class="pipeline-diagram" width="176mm" height="{bottom + high + 3}mm" viewBox="-2 0 180 {bottom + high + 3}" xmlns="http://www.w3.org/2000/svg">{"".join(parts)}</svg>'


def grades(width=160):
    """Final grade counts, one panel per subject on a shared scale."""
    left, panel, gap = 8, 23, 11
    step = (width - left) / 21
    top_count = 110
    parts = []
    for row, (key, name, fail) in enumerate([('Math', 'Mathematics', '32.9%'), ('Portuguese', 'Portuguese', '15.4%')]):
        base = 6 + panel + row * (panel + gap)
        counts = df[df.subject == key].G3.value_counts().reindex(range(21), fill_value=0)
        parts.append(text(0, base - panel - 1.5, name, 9, INK, strong=True))
        parts.append(text(width, base - panel - 1.5, f'{fail} of records below 10', 8, RED, 'end'))
        for value in (50, 100):
            y = base - panel * value / top_count
            parts += [line(left, y, width, y), text(left - 2, y + 1, value, 7, anchor='end')]
        for grade, count in counts.items():
            height = panel * count / top_count
            x = left + grade * step
            parts.append(rect(x + 0.5, base - height, step - 1, height, RED if grade < 10 else BAR))
            if grade == 0 or count == counts.max():
                parts.append(text(x + step / 2, base - height - 1, count, 7.5, INK, 'middle'))
        parts.append(line(left, base, width, base, INK, 0.25))
        parts.append(line(left + 10 * step, base - panel + 2, left + 10 * step, base, INK, 0.2, '0.8 0.8'))
    bottom = 6 + 2 * panel + gap
    parts += [text(left + g * step + step / 2, bottom + 4, g, 7.5, anchor='middle') for g in range(21)]
    parts.append(text(left + 10 * step + 1.2, 9, 'pass mark', 7.5, INK))
    parts.append(text(width, bottom + 9, 'Final grade (G3)', 8, anchor='end'))
    return svg(width, bottom + 10, parts)


def rate_bars(rows, width=150, label_width=36):
    """Horizontal pass-rate bars. rows: (label, note, rate, is_concern)."""
    pitch, parts = 9.2, []
    track = width - label_width - 14
    for i, (label, note, rate, concern) in enumerate(rows):
        y = i * pitch
        parts += [text(0, y + 3.4, label, 9, INK), text(0, y + 7, note, 7.5),
                  rect(label_width, y + 1.6, track * rate, 4.6, RED if concern else BAR),
                  text(label_width + track * rate + 2, y + 5.2, f'{rate:.1%}', 9, INK, strong=True)]
    parts.append(line(label_width, 0, label_width, len(rows) * pitch - 1, INK, 0.25))
    return svg(width, len(rows) * pitch, parts)


def failures():
    g = df.groupby('failures').passed.agg(['mean', 'size'])
    names = ['No past failure', 'One', 'Two', 'Three or more']
    return rate_bars([(name, f'{int(n)} records', m, i > 0) for i, (name, m, n) in enumerate(zip(names, g['mean'], g['size']))])


def absences():
    band = pd.cut(df.absences, [-1, 0, 4, 10, 20, 999], labels=['None', '1 to 4', '5 to 10', '11 to 20', 'Over 20'])
    g = df.groupby(band, observed=False).passed.agg(['mean', 'size'])
    return rate_bars([(str(name), f'{int(n)} records', m, False) for name, m, n in zip(g.index, g['mean'], g['size'])])


def study_and_plans(width=126):
    study = df.groupby('studytime').passed.mean()
    plans = df.groupby('higher').passed.mean().reindex(['no', 'yes'])
    height, base = 30, 36
    parts = [text(0, 3, 'Weekly study time', 9, INK, strong=True), text(88, 3, 'Plans higher education', 9, INK, strong=True)]

    def column(x, rate, label, colour):
        h = height * rate
        parts.extend([rect(x, base - h, 11, h, colour), text(x + 5.5, base - h - 1.5, f'{rate:.0%}', 9, INK, 'middle', True),
                      text(x + 5.5, base + 4.2, label, 8, anchor='middle')])

    for i, (label, rate) in enumerate(zip(['under 2 h', '2 to 5 h', '5 to 10 h', 'over 10 h'], study)):
        column(2 + i * 18, rate, label, BAR)
    column(91, plans['no'], 'No', RED)
    column(109, plans['yes'], 'Yes', BAR)
    parts += [line(0, base, 72, base, INK, 0.25), line(88, base, width, base, INK, 0.25)]
    return svg(width, base + 6, parts)


def correlations(width=150):
    labels = {'G2': 'Second period grade (G2)', 'G1': 'First period grade (G1)', 'failures': 'Past failures',
              'Medu': 'Mother’s education', 'Fedu': 'Father’s education', 'studytime': 'Study time',
              'Dalc': 'Workday alcohol', 'Walc': 'Weekend alcohol', 'goout': 'Going out', 'traveltime': 'Travel time',
              'absences': 'Absences', 'age': 'Age', 'freetime': 'Free time', 'health': 'Health',
              'famrel': 'Family relationships'}
    values = df[list(labels) + ['G3']].corr(method='spearman').G3.drop('G3')
    values = values.reindex(values.abs().sort_values(ascending=False).index)
    pitch, low, high, start = 5.4, -0.55, 1.15, 44
    scale = (width - start) / (high - low)
    zero = start - low * scale
    parts = [line(zero, 4, zero, 5 + pitch * len(values), INK, 0.25),
             text(zero - 2, 2.6, 'lower grade', 7.5, RED, 'end'), text(zero + 2, 2.6, 'higher grade', 7.5, INK)]
    for i, (name, value) in enumerate(values.items()):
        y = 7 + i * pitch
        x = zero + value * scale
        colour = RED if value < 0 else INK
        parts += [line(0, y + 2.6, width, y + 2.6, HAIR, 0.12), text(0, y + 1, labels[name], 8.5, INK),
                  line(zero, y, x, y, colour, 0.7), dot(x, y, 1.05, colour),
                  text(x + (-2.4 if value < 0 else 2.4), y + 1, f'{value:.2f}', 8, INK, 'end' if value < 0 else 'start')]
    return svg(width, 8 + pitch * len(values), parts)


def importance(width=150):
    labels = {'failures': 'Past failures', 'school': 'School', 'sex': 'Sex', 'Medu': 'Mother’s education',
              'schoolsup': 'School support', 'subject': 'Subject', 'higher': 'Higher education plans',
              'Dalc': 'Workday alcohol'}
    table = pd.read_csv(ROOT / 'artifacts/feature_importance_early.csv').head(8)
    pitch, start, top = 4.8, 40, 0.085
    scale = (width - start - 3) / top
    bottom = pitch * len(table) + 1
    parts = []
    for tick in (0, 0.02, 0.04, 0.06, 0.08):
        x = start + tick * scale
        parts += [line(x, 0, x, bottom), text(x, bottom + 4, f'{tick:.2f}', 7.5, anchor='middle')]
    for i, row in enumerate(table.itertuples()):
        y = 3.4 + i * pitch
        first = i == 0
        parts += [text(0, y + 1, labels.get(row.feature, row.feature), 8.5, INK, strong=first),
                  line(start + max(row.importance - row.std, 0) * scale, y, start + (row.importance + row.std) * scale, y, INK, 0.3),
                  dot(start + row.importance * scale, y, 1.4, INK if first else '#8a97ad')]
    parts.append(text(width, bottom + 9, 'Drop in macro-F1 when the column is shuffled (line: one standard deviation)', 8, anchor='end'))
    return svg(width, bottom + 10, parts)
