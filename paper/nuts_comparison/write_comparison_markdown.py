"""Write a Markdown copy of the current saved posterior-comparison report."""
from html.parser import HTMLParser
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'comparison'


class MarkdownReport(HTMLParser):
    """Convert the comparison report's headings, table, figure and links."""

    def __init__(self, base):
        super().__init__()
        self.base = Path(base)
        self.parts = []
        self.skipped = 0
        self.targets = []
        self.rows = None
        self.row = None
        self.cell = None

    def target(self, value):
        return value

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ('style', 'title'):
            self.skipped += 1
        if self.skipped:
            return

        if tag == 'table':
            self.rows = []
        elif tag == 'tr':
            self.row = []
        elif tag in ('td', 'th'):
            self.cell = []
        elif tag in ('h1', 'h2', 'h3'):
            self.parts.append('\n\n' + '#' * int(tag[1]) + ' ')
        elif tag in ('p', 'figure', 'figcaption'):
            self.parts.append('\n\n')
        elif tag == 'li':
            self.parts.append('\n- ')
        elif tag in ('b', 'strong'):
            self.parts.append('**')
        elif tag == 'code':
            self.parts.append('`')
        elif tag == 'a':
            self.targets.append(self.target(attrs['href']))
            self.parts.append('[')
        elif tag == 'img':
            alt = re.sub(r'\s+', ' ', attrs.get('alt', 'Figure'))
            self.parts.append(f'![{alt}]({self.target(attrs["src"])})')
        elif tag == 'br':
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('style', 'title'):
            self.skipped -= 1
            return
        if self.skipped:
            return

        if tag in ('td', 'th'):
            self.row.append(''.join(self.cell).strip().replace('|', r'\|'))
            self.cell = None
        elif tag == 'tr':
            self.rows.append(self.row)
            self.row = None
        elif tag == 'table':
            rows = self.rows[:1] + [['---'] * len(self.rows[0])]
            rows += self.rows[1:]
            self.parts.append('\n\n' + '\n'.join(
                '| ' + ' | '.join(row) + ' |' for row in rows) + '\n\n')
            self.rows = None
        elif tag in ('h1', 'h2', 'h3', 'p', 'ul', 'figure', 'figcaption'):
            self.parts.append('\n\n')
        elif tag == 'li':
            self.parts.append('\n')
        elif tag in ('b', 'strong'):
            self.parts.append('**')
        elif tag == 'code':
            self.parts.append('`')
        elif tag == 'a':
            self.parts.append('](' + self.targets.pop() + ')')

    def handle_data(self, data):
        if self.skipped:
            return

        value = re.sub(r'\s+', ' ', data)
        if self.cell is not None:
            self.cell.append(value)
        elif data.strip():
            self.parts.append(value)

    def markdown(self):
        text = ''.join(self.parts)
        text = re.sub(r'[ \t]+\n', '\n', text)
        text = re.sub(r'\n[ \t]+', '\n', text)
        return re.sub(r'\n{3,}', '\n\n', text).strip() + '\n'


def main():
    parser = MarkdownReport(OUTPUT)
    parser.feed((OUTPUT / 'report.html').read_text())
    parser.close()
    text = parser.markdown()
    if not text.startswith('# ') or '| Method |' not in text:
        raise ValueError('Comparison headings or table are missing')
    if text.count('![') != 1:
        raise ValueError('Expected one posterior-agreement figure')

    path = OUTPUT / 'report.md'
    temporary = path.with_suffix('.md.tmp')
    temporary.write_text(text)
    temporary.replace(path)
    print(f'Wrote Markdown comparison: {path}')


if __name__ == '__main__':
    main()
