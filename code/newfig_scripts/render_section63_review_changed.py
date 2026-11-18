"""Render new QA images exclusively inside paper/figures; never overwrite images."""
from pathlib import Path
import argparse
import re
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'paper/build_6_3/python_packages'))
from PIL import Image, ImageOps, ImageDraw

BIN = Path('C:/Users/21712/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--pages', nargs='*', type=int)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9]+', args.tag):
        parser.error('Use an alphanumeric version tag.')
    source = ROOT / 'paper/build_6_3/example_section63_updated.pdf'
    info = subprocess.run([str(BIN/'pdfinfo.exe'),str(source)],capture_output=True,check=True).stdout.decode('utf-8', errors='replace')
    total = int(re.search(r'Pages:\s+(\d+)',info).group(1))
    pages = args.pages or list(range(1,total+1))
    if len(set(pages)) != len(pages) or any(p < 1 or p > total for p in pages):
        raise ValueError('Invalid page numbers.')
    outdir = ROOT/'paper/figures'
    paths = [outdir/f'qa_section63_{args.tag}_page_{p:02d}_changed.png' for p in pages]
    contacts = [outdir/f'qa_section63_{args.tag}_contact_{i+1:02d}_changed.png' for i in range((len(paths)+3)//4)]
    if any(p.exists() for p in paths+contacts):
        raise FileExistsError('Use a fresh tag; previous images are preserved.')
    for page,path in zip(pages,paths):
        subprocess.run([str(BIN/'pdftoppm.exe'),'-f',str(page),'-l',str(page),'-singlefile','-r','100','-png',str(source),str(path.with_suffix(''))],check=True,capture_output=True)
        print(path)
    for i,contact in enumerate(contacts):
        group = paths[i*4:i*4+4]
        canvas = Image.new('RGB',(1240,1796),'#c8cdd1')
        draw = ImageDraw.Draw(canvas)
        for j,path in enumerate(group):
            with Image.open(path) as image:
                thumb = ImageOps.contain(image,(610,860))
                x,y=(j%2)*620+5,(j//2)*898+28
                canvas.paste(thumb,(x,y))
                draw.text((x+5,y-20),f'Page {pages[i*4+j]}',fill='black')
        with contact.open('xb') as stream:
            canvas.save(stream,format='PNG')
        print(contact)

if __name__ == '__main__':
    main()
