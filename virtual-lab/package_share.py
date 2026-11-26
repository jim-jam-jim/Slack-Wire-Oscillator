"""Build the offline single-file lab and ZIP from the current source."""
from pathlib import Path
import re
import zipfile

root = Path(__file__).resolve().parent
destination = root.parent / 'share'
destination.mkdir(exist_ok=True)
html = (root / 'index.html').read_text(encoding='utf-8')
html = re.sub(r'<link rel="stylesheet" href="style\.css(?:\?[^"]*)?">', lambda _: 
                    '<style>\n' + (root / 'style.css').read_text(encoding='utf-8') + '\n</style>', html)
for name in ('physics.js', 'rig3d.js', 'lab3d.bundle.js', 'app.js'):
    code = (root / name).read_text(encoding='utf-8')
    assert '</script' not in code.lower()
    html = re.sub(r'<script src="' + re.escape(name) + r'(?:\?[^"]*)?"></script>', lambda _: '<script>\n' + code + '\n</script>', html)
html = html.replace('href="./index.html"', 'href="#"')
assert not re.search(r'<script[^>]+src=|<link[^>]+href=', html)
notice=(root / 'THIRD-PARTY-NOTICES.txt').read_text(encoding='utf-8')
html = html.replace('</head>', '<!--\n' + notice.replace('--', '—') + '\n-->\n</head>')
filename = 'Slack-Wire-3D-Virtual-Lab.html'
(destination / filename).write_text(html, encoding='utf-8')
with zipfile.ZipFile(destination / 'Slack-Wire-3D-Virtual-Lab.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    archive.write(destination / filename, filename)
    archive.write(destination / 'OPEN-ME.txt', 'OPEN-ME.txt')
    archive.write(root / 'THIRD-PARTY-NOTICES.txt', 'THIRD-PARTY-NOTICES.txt')
with zipfile.ZipFile(destination / 'Slack-Wire-3D-Virtual-Lab.zip') as archive:
    assert archive.testzip() is None
print('Updated standalone HTML and ZIP in', destination)
