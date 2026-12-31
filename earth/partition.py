
#!/usr/bin/env python3
"""Offline vertical science Short. Dependencies: numpy, Pillow, FFmpeg."""
# https://youtube.com/shorts/s2GNe5x-tdo?feature=share
'''
Sources
Integer partitions — https://en.wikipedia.org/wiki/Partition_(number_theory)
'''
import argparse
from functools import lru_cache
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W,H=540,960
TAU=2*math.pi
RESAMPLE=Image.Resampling.LANCZOS
DURATION=36
BEAT=6
WHITE='#f7f2df'
CYAN='#83f3e4'
GOLD='#ffc078'
PINK='#ff83b5'
MUTED='#7a9fae'
GRID='#263b4a'
DARK='#08131e'


def smooth(x):
    a=np.clip(x,0,1)
    return a*a*(3-2*a)


def rgb(s):
    return tuple(bytes.fromhex(s.lstrip('#'))) if isinstance(s,str) else tuple(s)


def mix(a,b,u):
    return tuple(round(x+(y-x)*u) for x,y in zip(rgb(a),rgb(b)))


@lru_cache(maxsize=128)
def font(size,family='sans',bold=False):
    choices={'sans':'DejaVuSans','serif':'DejaVuSerif','mono':'DejaVuSansMono','italic':'DejaVuSerif'}
    name=choices[family]+('-Italic' if family=='italic' else '-Bold' if bold else '')+'.ttf'
    for candidate in (str(Path(__file__).resolve().parent/'fonts'/name),name,str(Path('/usr/share/fonts/truetype/dejavu')/name)):
        try: return ImageFont.truetype(candidate,max(8,int(size)))
        except OSError: pass
    try: return ImageFont.load_default(size=max(8,int(size)))
    except TypeError: return ImageFont.load_default()


def line(im,a,b,c,width=1):
    ImageDraw.Draw(im).line([tuple(a),tuple(b)],fill=rgb(c),width=width)


def path(im,points,c,width=1):
    if len(points)>1: ImageDraw.Draw(im).line([tuple(p) for p in points],fill=rgb(c),width=width,joint='curve')


def polygon(im,points,c):
    if len(points)>2: ImageDraw.Draw(im).polygon([tuple(p) for p in points],fill=rgb(c))


def dot(im,p,r,c,outline=None,width=1):
    x,y=p
    ImageDraw.Draw(im).ellipse((x-r,y-r,x+r,y+r),fill=rgb(c) if c is not None else None,outline=rgb(outline) if outline else None,width=width)


def rect(im,box,c,outline=None,width=1,radius=0):
    d=ImageDraw.Draw(im)
    if radius: d.rounded_rectangle(box,radius,fill=rgb(c) if c else None,outline=rgb(outline) if outline else None,width=width)
    else: d.rectangle(box,fill=rgb(c) if c else None,outline=rgb(outline) if outline else None,width=width)


def tag(im,p,text,c=WHITE,size=16,family='mono',anchor='lt',bold=False):
    ImageDraw.Draw(im).text(tuple(p),str(text),font=font(size,family,bold),fill=rgb(c),anchor=anchor)


def glow_path(im,p,c,width=2):
    path(im,p,mix(DARK,c,.22),width+8)
    path(im,p,mix(DARK,c,.48),width+3)
    path(im,p,c,width)


def glow_dot(im,p,c,r=5):
    dot(im,p,r+7,mix(DARK,c,.19)); dot(im,p,r+3,mix(DARK,c,.5)); dot(im,p,r,c)


def background(seed,accent):
    y,x=np.mgrid[0:H,0:W].astype(np.float32); x/=W; y/=H
    rng=np.random.default_rng(seed)
    gl=np.exp(-((x-.48)/.65)**2-((y-.49)/.40)**2)
    vign=np.clip(1-.65*((x-.5)**2+(y-.48)**2),0,1)
    colors=np.array([8,14,24])+gl[...,None]*(np.asarray(rgb(accent))*.075+np.array([4,7,13]))
    colors*=vign[...,None]; colors+=rng.normal(0,.65,(H,W,1))
    im=Image.fromarray(np.uint8(np.clip(colors,0,255)))
    for _ in range(110):
        xx,yy=rng.integers(0,W),rng.integers(198,765)
        dot(im,(xx,yy),.6,mix('#14232f',accent,float(rng.uniform(.02,.14))))
    return im


def wrap(text,face,width):
    rows=['']; d=ImageDraw.Draw(Image.new('RGB',(1,1)))
    for word in text.split():
        cand=(rows[-1]+' '+word).strip()
        if rows[-1] and d.textlength(cand,font=face)>width: rows.append(word)
        else: rows[-1]=cand
    return rows


def fade_panel(w,h,color,top=True):
    u=np.linspace(0,1,h,dtype=np.float32)
    a=(1-u)**.85 if top else smooth(u/.72)
    data=np.zeros((h,w,4),dtype=np.uint8); data[:,:,:3]=rgb(color); data[:,:,3]=np.uint8(a[:,None]*244)
    return Image.fromarray(data,'RGBA')


def editorial_cards(width):
    s=width/W; accent=VIDEO['accent']; panel=VIDEO['panel']; ink=WHITE
    head=fade_panel(width,round(255*s),panel)
    d=ImageDraw.Draw(head); d.line((35*s,55*s,69*s,55*s),fill=rgb(accent),width=max(1,round(2*s)))
    d.text((80*s,47*s),VIDEO['eyebrow'],font=font(round(13*s),'mono'),fill=rgb(accent))
    rows=VIDEO['headline'].split('\n')
    for size in range(47 if len(rows)==3 else 53,27,-1):
        faces=[font(round(size*s),'italic' if i==len(rows)-1 else 'serif') for i in range(len(rows))]
        if all(d.textlength(r,font=f)<464*s for r,f in zip(rows,faces)): break
    for i,(r,f) in enumerate(zip(rows,faces)):
        d.text((35*s,(83+i*size*1.04)*s),r,anchor='lt',font=f,fill=rgb(accent if i==len(rows)-1 else ink))
    sections=[]; captions=[]
    for cue,beat in zip(VIDEO['cues'],VIDEO['beats']):
        sec=fade_panel(width,round(125*s),panel); ds=ImageDraw.Draw(sec)
        ds.line((35*s,50*s,66*s,50*s),fill=rgb(accent),width=max(1,round(2*s)))
        ds.text((77*s,43*s),VIDEO['eyebrow'],font=font(round(12*s),'mono'),fill=rgb(accent))
        for k in range(23,15,-1):
            f=font(round(k*s),'sans',True)
            if ds.textlength(cue,font=f)<470*s: break
        ds.text((35*s,72*s),cue,font=f,fill=rgb(ink)); sections.append(sec)
        cap=fade_panel(width,round(187*s),panel,False); dc=ImageDraw.Draw(cap)
        dc.line((35*s,38*s,35*s,114*s),fill=rgb(accent),width=max(1,round(2*s)))
        for k in range(25,17,-1):
            f=font(round(k*s),'sans',True); rows2=wrap(beat,f,432*s)
            if len(rows2)<=3: break
        for i,r in enumerate(rows2): dc.text((50*s,(78+(i-(len(rows2)-1)/2)*29)*s),r,font=f,fill=rgb(ink),anchor='lm')
        f=font(round(11*s),'mono')
        dc.text((35*s,130*s),VIDEO['model'],font=f,fill=rgb(accent))
        captions.append(cap)
    return head,sections,captions


def finish(state,t,width,height,cards):
    im=scene(state,t).resize((width,height),RESAMPLE).convert('RGBA'); s=width/W
    head,sections,captions=cards; cue=min(5,int(t//BEAT))
    if t<5.2: overlay=head
    elif t<6:
        overlay=head.copy(); overlay.putalpha(overlay.getchannel('A').point(lambda p: round(p*(1-float(smooth((t-5.2)/.8))))))
    else: overlay=sections[cue]
    im.alpha_composite(overlay,(0,0)); cap=captions[cue]; im.alpha_composite(cap,(0,height-cap.height))
    d=ImageDraw.Draw(im); y=round(920*s)
    d.line((35*s,y,502*s,y),fill=rgb('#4b525f'),width=max(1,round(s)))
    d.line((35*s,y,(35+467*t/DURATION)*s,y),fill=rgb(VIDEO['accent']),width=max(1,round(2*s)))
    return im.convert('RGB')


def timecode(t):
    ms=round(t*1000); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); sec,ms=divmod(ms,1000)
    return f'{h:02}:{m:02}:{sec:02},{ms:03}'


def write_sidecars(output):
    slug=VIDEO['slug']; beats=VIDEO['beats']
    (output/f'{slug}.srt').write_text(''.join(f'{i+1}\n{timecode(i*BEAT)} --> {timecode((i+1)*BEAT)}\n{b}\n\n' for i,b in enumerate(beats)),encoding='utf-8')
    chapters='\n'.join(f'{i*BEAT//60:02}:{i*BEAT%60:02}  {b}' for i,b in enumerate(beats))
    (output/f'{slug}_narration.txt').write_text(chapters+'\n',encoding='utf-8')
    sources='\n'.join(f'{a} — {b}' for a,b in VIDEO['sources'])
    (output/f'{slug}_youtube.txt').write_text(f"TITLE\n{VIDEO['title']}\n\nDESCRIPTION\n{VIDEO['description']}\n\nMODEL & LIMITATIONS\n{VIDEO['method']}\n\nSources\n{sources}\n\n{VIDEO['hashtags']}\n\nNARRATION AND TIMING\n{chapters}\n\nTAGS\n{', '.join(VIDEO['tags'])}\n",encoding='utf-8')


def narration_path():
    folder=Path(__file__).resolve().parent
    for base in (folder.parent/'audio',folder/'audio',folder):
        for ext in ('.m4a','.wav','.mp3'):
            p=base/(VIDEO['slug']+ext)
            if p.is_file(): return p
    return None


def main():
    parser=argparse.ArgumentParser(description=VIDEO['title'])
    parser.add_argument('--output',type=Path,default=Path('.'))
    parser.add_argument('--width',type=int,default=1080,help='Vertical 9:16 width; defaults to 1080.')
    parser.add_argument('--fps',type=int,default=30)
    parser.add_argument('--preview-seconds',type=float,help='Render opening only; full sidecars still written.')
    parser.add_argument('--stills',action='store_true',help='Export PNG stills at 1, 15 and 28 seconds (or equivalent).')
    parser.add_argument('--stills-only',action='store_true',help='Export stills and sidecars without MP4.')
    parser.add_argument('--no-voice',action='store_true',help='Use original synthesized ambient score only.')
    parser.add_argument('--audio',type=Path,help='Use a supplied, timed narration or full audio mix.')
    parser.add_argument('--metadata-only',action='store_true',help='Write SRT, narration and YouTube TXT only.')
    args=parser.parse_args()
    if args.width<180 or args.width%2 or not 1<=args.fps<=120: parser.error('width must be even and >=180; fps must be 1–120')
    if args.preview_seconds is not None and (not math.isfinite(args.preview_seconds) or args.preview_seconds<=0): parser.error('preview seconds must be finite and positive')
    if args.audio and args.no_voice: parser.error('choose --audio or --no-voice, not both')
    if args.audio and not args.audio.is_file(): parser.error('audio file not found')
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True); write_sidecars(output)
    if args.metadata_only: print(f'Wrote sidecars to {output}'); return
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg and not args.stills_only: parser.error('Install FFmpeg and add it to PATH.')
    width=args.width; height=2*round(width*8/9)
    duration=min(args.preview_seconds or DURATION,DURATION); count=math.ceil(duration*args.fps)
    audio=None if args.no_voice else (args.audio or narration_path())
    state=setup(); cards=editorial_cards(width)
    if args.stills or args.stills_only:
        folder=output/(VIDEO['slug']+'_stills'); folder.mkdir(exist_ok=True)
        for stamp in (1,round(DURATION*15/36),round(DURATION*28/36)):
            finish(state,stamp,width,height,cards).save(folder/f'{stamp:02d}s.png')
        print(f'Wrote stills to {folder}')
    if args.stills_only: return
    slug=VIDEO['slug']+('_preview' if duration<DURATION else ''); final=output/(slug+'.mp4')
    with tempfile.TemporaryDirectory(dir=output,prefix='.render-') as tmp:
        tmp=Path(tmp); audio_path=audio or tmp/'score.wav'; rendered=tmp/'finished.mp4'
        if audio is None: score_only(count/args.fps,audio_path)
        cmd=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{width}x{height}', '-framerate',str(args.fps),'-i','-', '-i',str(audio_path),'-map','0:v:0', '-map','1:a:0','-af','apad', '-c:v','libx264','-preset','fast','-threads','2','-crf','17','-pix_fmt','yuv420p','-vf','scale=out_color_matrix=bt709','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-c:a','aac','-b:a','160k','-t',f'{count/args.fps:.9f}','-movflags','+faststart',str(rendered)]
        worker=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for i in range(count):
                worker.stdin.write(finish(state,i/args.fps,width,height,cards).tobytes())
                if i%(args.fps*BEAT)==0: print(f"{VIDEO['title']} | {i+1}/{count} frames",flush=True)
        finally:
            try: worker.stdin.close()
            finally: status=worker.wait()
        if status: raise RuntimeError(f'FFmpeg failed: {status}')
        rendered.replace(final)
    print(f'Created {final}\nAudio: '+('supplied audio' if audio else 'original synthesized score (no narration file supplied)'))

def center(im,y,text,c=WHITE,size=19,x=270):
    tag(im,(x,y),text,c,size,'mono','mm',True)

def frame(state,t):
    return state.copy(), min(5,int(t//6)), (t%6)/6

def setup():
    return background(VIDEO['seed'],VIDEO['accent'])

from PIL import ImageChops
from math import sin,cos,pi

def ease(v):
    x=max(0,min(1,v))
    return x*x*(3-2*x)

def polar(x,y,r,a):
    return x+r*cos(a),y+r*sin(a)

def label(im,x,y,s,c=WHITE,size=22,limit=450):
    s=str(s)
    size=min(size,int(limit/(.61*max(1,len(s)))))
    center(im,y,s,c,max(10,size),x)

def cube(im,x,y,w,c):
    h=w*.24
    polygon(im,[(x,y),(x+w,y),(x+w+h,y-h),(x+h,y-h)],mix(c,WHITE,.38))
    polygon(im,[(x+w,y),(x+w+h,y-h),(x+w+h,y+w-h),(x+w,y+w)],mix(DARK,c,.48))
    rect(im,(x,y,x+w,y+w),mix(DARK,c,.79),c,1,2)

def scene(state,t):
    im,b,u=frame(state,t)
    a=VIDEO['accent']
    for i in range(85):
        z=(i%7+1)/7
        x=(i*193+17*sin(i+t*.33)+t*z*4)%540
        y=170+(i*157-t*(4+z*9))%610
        dot(im,(x,y),z*1.3,mix(DARK,a,.16+.24*z*(1+sin(i+t))))
    draw(im,b,u,t,a)
    # A restrained lens push keeps the outer labels inside the title-safe area.
    z=1+.047*ease(u) if b%2==0 else 1+.047*ease(1-u)
    dx,dy=270/z,480/z
    im=im.resize(im.size,Image.Resampling.BICUBIC,box=(270-dx,480-dy,270+dx,480+dy))
    # Bloom only on highlights. Keep the editorial type outside the optics.
    small=im.resize((180,320),Image.Resampling.BILINEAR)
    light=small.point([max(0,i-74) for i in range(256)]*3)
    im=ImageChops.add(im,light.filter(ImageFilter.GaussianBlur(5)).resize(im.size))
    pulse=1-ease(u*13)
    if b and pulse:
        im=Image.blend(im,Image.new('RGB',im.size,a),.09*pulse)
    return im

def score_only(duration,output):
    rate=24000
    t=np.arange(round(rate*duration))/rate
    base=VIDEO['sound']
    audio=np.zeros((len(t),2))
    rng=np.random.default_rng(VIDEO['seed'])
    for j in range(6):
        start=j*6
        if start>=duration: break
        root=base*(1,.8,1.2,.75,.9,1)[j]
        seg=slice(start*rate,(start+8)*rate)
        x=t[seg]-start
        for i,r in enumerate((1,2,3,4,4.8,6)):
            env=smooth(x/.7)*smooth((8-x)/2)
            for ch in range(2):
                audio[seg,ch]+=.062/(1+i*.44)*env*np.sin(TAU*root*r*x*(1+.001*ch)+.4*np.sin(x+i))
        hit=.19*np.exp(-4*x)*np.sin(TAU*(45*x+5*(1-np.exp(-15*x))))
        air=np.convolve(rng.normal(size=len(x)),np.ones(15)/15,'same')[:len(x)]
        audio[seg]+=(hit+.08*air*np.exp(-((x-5.92)/.48)**2))[:,None]
        for k in range(8):
            d=np.maximum(0,x-k*.75)
            freq=root*(4,6,8,12,9,8,6,4)[(k+VIDEO['seed'])%8]
            tone=.068*np.exp(-2.3*d)*smooth(d/.012)*(np.sin(TAU*freq*d)+.25*np.sin(TAU*freq*2.003*d))
            audio[seg]+=tone[:,None]*np.array([.62,1])[::1 if k%2 else -1]
    audio*=(smooth(t/.06)*smooth((duration-t)/.65))[:,None]
    with wave.open(str(output),'wb') as f:
        f.setnchannels(2);f.setsampwidth(2);f.setframerate(rate)
        f.writeframes(np.int16(np.tanh(audio)*32000).tobytes())


@lru_cache(None)
def stairs(total=20,cap=20):
    if not total: return ((),)
    return tuple((h,)+tail for h in range(min(cap,total),0,-1) for tail in stairs(total-h,h-1))

def draw(im,b,u,t,a):
    shapes=[p for p in stairs() if len(p)>1]
    if b==5:
        counts=[sum(len(p)==j for p in shapes) for j in range(2,6)]
        for j,count in enumerate(counts):
            x=107+j*106
            h=count*12*ease(u*3-j*.25)
            rect(im,(x-31,630-h,x+31,630),mix(DARK,a,.55),a,2,6)
            label(im,x,602-h,count,WHITE,27)
            label(im,x,661,f'{j+2} COL',MUTED,15)
        label(im,270,735,' + '.join(map(str,counts))+f' = {sum(counts)}',a,26)
        return
    heights=[(7,6,4,2,1),(8,6,4,2),(9,5,4,2),(7,7,4,2),(6,5,4,3,2,1)][b]
    label(im,270,249,['20 BLOCKS','20 BLOCKS','20 BLOCKS','TIE   /   INVALID','21 BLOCKS   /   ONE TOO MANY'][b],a,21)
    for i,h in enumerate(heights):
        x=263+44*(i-len(heights)/2)
        for j in range(h):
            k=sum(heights[:i])+j
            v=ease(u*7-k*.245) if b==0 else 1
            if v==0: continue
            c=PINK if (b==3 and i<2) or (b==4 and k==20) else mix(CYAN,a,i/5)
            xx=x
            y=678-42*(j+1)-90*(1-v)
            if b==2 and i==0 and j==8:
                p=ease(u*1.7)
                xx+=44*(1-p);y+=126*(1-p)-74*sin(pi*p);c=GOLD
            cube(im,xx,y,39,c)
        label(im,x+19,709,h,WHITE,23)

VIDEO = {'slug': '017_partitions',
 'title': 'How Many Ways Can You Stack 20 Blocks Like Stairs?',
 'headline': 'Twenty blocks.\nHow many stairs?',
 'eyebrow': '017    /    INTEGER PARTITIONS',
 'accent': '#ffc582',
 'panel': '#091522',
 'model': 'INTEGER PARTITIONS',
 'seed': 917,
 'sound': 49,
 'description': 'Use all twenty blocks. Each column must be shorter than the '
                'last. Add the counts for two through five columns. We get '
                'sixty-three staircases.',
 'method': 'Partitions into distinct positive parts, with at least two parts. '
           'Mirror images count once.',
 'sources': [('Integer partitions',
              'https://en.wikipedia.org/wiki/Partition_(number_theory)')],
 'cues': ('Build a staircase',
          'One possible shape',
          'Another solution',
          'No ties allowed',
          'How tall can it get?',
          'Count every shape'),
 'beats': ('Use all twenty blocks. Each column must be shorter than the last.',
           'Eight, six, four, two. That’s one way to spend all twenty.',
           'Move a single block. Nine, five, four, two makes another '
           'staircase.',
           'Equal heights break our rule. And a single tower has no step.',
           'Six columns need at least twenty-one blocks. So we stop at five.',
           'Add the counts for two through five columns. We get sixty-three '
           'staircases.'),
 'tags': ['Integer partitions',
          'math visualization',
          'Python',
          'number theory'],
 'hashtags': '#Shorts #Math #Python'}

if __name__ == "__main__":
    main()
