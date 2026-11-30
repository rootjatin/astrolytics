#!/usr/bin/env python3
"""Offline vertical science Short. Dependencies: numpy, Pillow, FFmpeg."""
# Output ; https://www.youtube.com/shorts/icxq8Lp9ZP8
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
    for candidate in (name,str(Path('/usr/share/fonts/truetype/dejavu')/name)):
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


def arrow(im,a,b,c=CYAN,width=2):
    line(im,a,b,c,width)
    delta=np.asarray(b)-a; n=np.linalg.norm(delta)
    if n>1:
        d=delta/n; q=np.array([-d[1],d[0]])
        polygon(im,[b,np.asarray(b)-d*11+q*5,np.asarray(b)-d*11-q*5],c)


def grid(im,x0=36,y0=287,x1=504,y1=714,step=47):
    for x in range(int(x0),int(x1)+1,step): line(im,(x,y0),(x,y1),GRID)
    for y in range(int(y0),int(y1)+1,step): line(im,(x0,y),(x1,y),GRID)


def glow_path(im,p,c,width=2):
    path(im,p,mix(DARK,c,.22),width+8)
    path(im,p,mix(DARK,c,.48),width+3)
    path(im,p,c,width)


def glow_dot(im,p,c,r=5):
    dot(im,p,r+7,mix(DARK,c,.19)); dot(im,p,r+3,mix(DARK,c,.5)); dot(im,p,r,c)


def heat(im,xy,c,strength=1.,radius=1):
    """Add particle density with a soft halo, vectorized at half resolution."""
    xy=np.asarray(xy)
    if not len(xy): return
    xx=np.rint(xy[:,0]/2).astype(int); yy=np.rint(xy[:,1]/2).astype(int)
    mask=(xx>=0)&(xx<W//2)&(yy>=0)&(yy<H//2)
    weights=np.broadcast_to(strength,(len(xy),))[mask]
    hist=np.bincount((yy[mask]*(W//2)+xx[mask]),weights=weights,minlength=W*H//4).reshape(H//2,W//2)
    density=np.uint8(np.clip(255*(1-np.exp(-hist)),0,255))
    layer=Image.fromarray(density).resize((W,H),Image.Resampling.BILINEAR)
    soft=layer.filter(ImageFilter.GaussianBlur(radius*3))
    alpha=(np.asarray(layer,dtype=np.float32)*.78+np.asarray(soft,dtype=np.float32)*.6)/255
    arr=np.asarray(im,dtype=np.float32); arr=arr+(255-arr)*np.clip(alpha[...,None],0,1)*(np.asarray(rgb(c))/255)
    im.paste(Image.fromarray(np.uint8(np.clip(arr,0,255))))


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


def plaque(im,value,sub,c=CYAN,p=(43,712)):
    x,y=p
    tag(im,(x,y),value,c,26,'serif',bold=True)
    tag(im,(x,y+35),sub,MUTED,12)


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


def score_only(duration,output):
    rate=24000; t=np.arange(round(rate*duration))/rate; rng=np.random.default_rng(VIDEO['seed']); base=VIDEO['sound']
    audio=np.zeros(t.size)
    for i,r in enumerate((1,1.5,2,2.997)):
        audio+=.055/(i+1)*np.sin(TAU*base*r*t+.9*np.sin(.31*t+i))
    pulse=np.exp(-5*((t*1.22)%1)); audio+=.047*pulse*np.sin(TAU*base*.5*t)
    audio+=.035*np.convolve(rng.normal(size=t.size),np.ones(13)/13,'same')
    for offset in range(0,math.ceil(duration),BEAT):
        delta=np.maximum(0,t-offset); audio+=.04*np.exp(-3*delta)*np.sin(TAU*320*np.log1p(3*delta)/3)*(t>=offset)
    audio*=smooth(t/.3)*smooth((duration-t)/.4)
    with wave.open(str(output),'wb') as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(rate); f.writeframes(np.int16(np.clip(audio,-1,1)*32767).tobytes())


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

# Waves: exact linear superposition, plus a clearly labeled breaking-wave schematic.
def setup():
    return background(VIDEO['seed'],VIDEO['accent'])


def superposition(state,t):
    im=state.copy(); x=np.linspace(0,1,480); a=1.08*t/DURATION
    # Two translating, localized packets of identical shape.
    z1=x-(.03+.94*a); z2=x-(.97-.94*a)
    u=np.exp(-(z1/.126)**2)*np.cos(TAU*z1/.23)
    v=np.exp(-(z2/.126)**2)*np.cos(TAU*z2/.23)
    xx=32+476*x
    for j,(y,s,c,label) in enumerate(((305,u,CYAN,'RIGHT-MOVING WAVE'),(475,v,GOLD,'LEFT-MOVING WAVE'),(657,u+v,'#f5f7d7','SUM OF THE TWO WAVES'))):
        top=y-75; bottom=y+75
        rect(im,(25,top,515,bottom),'#0b1a29','#294551',radius=9)
        for k in range(7):
            px=32+k*79; line(im,(px,top+20),(px,bottom-10),'#1c303d')
        line(im,(32,y),(508,y),'#46616c')
        tag(im,(39,top+9),label,c,12)
        points=np.c_[xx,y-34*s] if j<2 else np.c_[xx,y-32*s]
        polygon(im,np.vstack(([xx[0],y],points,[xx[-1],y])),mix('#0b1a29',c,.20))
        glow_path(im,points,c,3)
        if j<2:
            cx=32+476*((.03+.94*a) if j==0 else (.97-.94*a)); yy=y+54
            if 58<cx<484: arrow(im,(cx-22 if j==0 else cx+22,yy),(cx+22 if j==0 else cx-22,yy),c)
    tag(im,(270,748),'y = y₁ + y₂',WHITE,22,'serif',anchor='mt')
    return im


def breaking(state,t):
    im=state.copy(); progress=float(smooth(t/28)); base=610
    x=np.linspace(24,516,340); q=np.linspace(-math.pi,math.pi,340)
    # A trochoidal profile steepens near the crest; beyond overturning it is
    # a stylized parametric geometry, NOT a CFD solution.
    amp=48+79*progress; steep=.12+1.42*float(smooth((t-3)/24))
    center=226+75*progress; span=232
    xx=center+span*q/math.pi-steep*span/math.pi*np.sin(q)*np.exp(-.18*q*q)+70*max(0,steep-.5)*np.exp(-q*q/.75)
    yy=base-amp*(np.cos(q)+.32*np.cos(2*q))*np.exp(-.18*q*q)
    # Extend the analytic section to calm water outside the window.
    pts=np.vstack(([0,base],np.c_[xx,yy],[540,base]))
    d=ImageDraw.Draw(im)
    # Ocean cross-section: layers sweep into the curved crest.
    polygon(im,np.vstack((pts,[540,747],[0,747])),'#123d55')
    for i in range(14,0,-1):
        c=mix('#154861','#41b8c1',(14-i)/15)
        shifted=pts.copy(); shifted[:,1]+=i*7
        polygon(im,np.vstack((shifted,[540,747],[0,747])),c)
    # Redraw deep contour bands along a fraction of the surface shape.
    for i in (17,35,60,85):
        shifted=pts.copy(); shifted[:,1]+=i
        path(im,shifted,mix('#113749','#73ded9',.28*(1-i/110)),1)
    glow_path(im,pts,'#d0fff3',3)
    # Foam follows the front lip, then rolls into a decorative spray.
    rng=np.random.default_rng(VIDEO['seed']); n=210; phase=rng.random(n)
    crest=np.argmin(yy); at=pts[crest+1]; age=(phase+t*.37)%1
    active=float(smooth((t-16)/7)); spread=active*(10+80*age)
    px=at[0]+spread+rng.normal(0,8,n)*active; py=at[1]+(age**2*84-age*57)*active+rng.normal(0,5,n)*active
    if active>.01: heat(im,np.c_[px,py],WHITE,active*.44*(1-age),2)
    # Ocean bed and idealized characteristic speed annotation.
    polygon(im,[(0,754),(130,750),(300,727),(540,682),(540,766),(0,766)],'#6d594c')
    path(im,[(0,754),(130,750),(300,727),(540,682)],'#c7a886',2)
    arrow(im,(95,695),(190,695),MUTED); arrow(im,(355,653),(410,653),GOLD)
    tag(im,(40,714),'DEEPER',WHITE,12); tag(im,(384,669),'SHALLOWER',WHITE,12)
    tag(im,(43,277),'c ≈ √(g h)',CYAN,29,'serif')
    tag(im,(43,314),'LONG-WAVE SPEED',MUTED,13)
    tag(im,(43,351),'SCHEMATIC PROFILE',GOLD,12)
    if t<18:
        arrow(im,(at[0]-66,at[1]-47),(at[0]+54,at[1]-47),GOLD)
        tag(im,(at[0]-64,at[1]-69),'CREST',GOLD,13)
    else:
        tag(im,(40,390),'OVERTURNING LIP',GOLD,15)
        arrow(im,(171,413),(at[0]+16,at[1]+10),GOLD)
    return im

def scene(state,t):
    return superposition(state,t) if VIDEO['scene']=='waves' else breaking(state,t)


VIDEO = {'slug': '47_the_mathematics_of_a_breaking_wave',
 'title': 'The Mathematics of a Breaking Wave',
 'headline': 'The Mathematics of\na Breaking Wave',
 'scene': 'breaking',
 'eyebrow': 'WAVE TRANSFORMATION',
 'accent': '#92e7dc',
 'panel': '#0a1724',
 'model': 'PARAMETRIC SCHEMATIC / NOT CFD',
 'seed': 4764,
 'sound': 52,
 'description': 'A water wave grows steeper as it moves across a shallowing seabed. Follow the '
                'characteristic speed and the curling crest.',
 'method': 'The visual is a stylized parametric trochoidal cross-section with increasing height and '
           'steepness. The shallow-water speed approximation c≈sqrt(gh) is explanatory; curling and '
           'foam are schematic rather than a hydrodynamic prediction.',
 'sources': [('TU Delft coastal dynamics — Wave breaking',
              'https://geo.libretexts.org/Bookshelves/Oceanography/Coastal_Dynamics_%28Bosboom_and_Stive%29/05%3A_Coastal_hydrodynamics/5.02%3A_Wave_transformation/5.2.5%3A_Wave_breaking')],
 'cues': ['A wave approaches shore',
          'The water gets shallower',
          'Long waves slow down',
          'The crest grows steeper',
          'The crest can overturn',
          'Energy is dissipated'],
 'beats': ['A wave approaching the shore begins to change as the seabed rises.',
           'In shallow water, long-wave speed is approximately the square root of gravity times depth.',
           'As the water shallows, shoaling can make the wave taller and steeper.',
           'Eventually, particle speeds near the crest can become too high for the wave to remain '
           'stable.',
           'The crest can spill forward or curl into an overturning lip, as illustrated here.',
           'Breaking transfers organized wave energy into turbulence, foam, and motion.'],
 'tags': ['shorts',
          'science',
          'python',
          'math visualization',
          'wave physics',
          'simulation',
          'educational'],
 'hashtags': '#Shorts #Mathematics #Wavephysics'}
DURATION=36
BEAT=6


if __name__ == "__main__":
    main()

