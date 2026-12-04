"""Test each OCR engine independently; no real project images are uploaded."""
from PIL import Image, ImageDraw, ImageFont
from engines import Engines
import argparse, traceback, sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--paddle',action='store_true');p.add_argument('--constrained',action='store_true',help='Test TrOCR identifier-only decoding');args=p.parse_args()
    im=Image.new('RGB',(380,110),'white');d=ImageDraw.Draw(im)
    try:font=ImageFont.truetype('arial.ttf',64)
    except OSError:font=ImageFont.load_default()
    d.text((20,12),'D1000',fill='black',font=font)
    e=Engines();checks=[('TrOCR',lambda:e.trocr_batch([im])),('RapidOCR handwriting',lambda:e.rapid_hand_line(im))]
    if args.constrained:checks.append(('TrOCR constrained',lambda:e.trocr_batch([im],constrained=True)))
    if args.paddle:checks.append(('Paddle',lambda:e.paddle_batch([im])))
    failed=0
    for name,fn in checks:
        print(f'\n--- {name} ---',flush=True)
        try:
            result=fn();print(f'{name} returned: {result}',flush=True)
            if not result or result==[[]]:
                print(f'{name}: no recognition output',flush=True);failed+=1
        except Exception:
            failed+=1;traceback.print_exc()
    print(f'\nModel adapter test: {len(checks)-failed}/{len(checks)} returned output. This is not an accuracy benchmark.',flush=True)
    return int(bool(failed))

if __name__=='__main__':sys.exit(main())
